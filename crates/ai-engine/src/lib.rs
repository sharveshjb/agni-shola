//! AI & DSP engine for AGNI-SHOLA.
//!
//! - 8-feature `[65536, 8]` matrix builder with strict range clamping.
//! - Optional `ort` (`load-dynamic`) ONNX inference with graceful pure-Rust fallback.
//!   Never claims live ONNX when bypassed: always returns `PropensitySource`.
//! - Pure-Rust `rustfft` acoustic crackle trigger (`16 kHz` mono, `512`-pt Hann FFT,
//!   `256`-sample hop, `59` complete frames per `0.975 s` window, no edge padding).

use core_types::{ModelValidationMetrics, PropensitySource, TerrainGrid, WeatherState, NUM_CELLS};
use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, FftPlanner};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub const FEATURE_COUNT: usize = 8;
pub const SAMPLE_RATE_HZ: usize = 16_000;
pub const FFT_SIZE: usize = 512;
pub const HOP_SIZE: usize = 256;
pub const WINDOW_SAMPLES: usize = 15_600;
pub const COMPLETE_FRAMES_PER_WINDOW: usize = 59; // (15600 - 512) / 256 + 1
pub const CRACKLE_RATIO_THRESHOLD: f32 = 2.5;
pub const CRACKLE_M_REQUIRED: usize = 3;
pub const CRACKLE_N_WINDOWS: usize = 5;

/// Output of a propensity inference pass.
#[derive(Debug, Clone)]
pub struct PropensityResult {
    pub scores: Vec<f32>,
    pub source: PropensitySource,
    pub inference_ms: f32,
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default
    }
}

/// Builds the exact 8-feature `[num_cells, 8]` matrix with clamped ranges.
///
/// Columns:
/// `[0]` `elevation_m / 2600.0` clamped to `[0.0, 1.0]`
/// `[1]` `slope_rad / 1.0` clamped to `[0.0, 1.0]`
/// `[2]` `cos(aspect_rad)` clamped to `[-1.0, 1.0]`
/// `[3]` `fuel_flammability_code` clamped to `[0.0, 1.0]`
/// `[4]` `(ambient_temp_c - 5.0) / 35.0` clamped to `[0.0, 1.0]`
/// `[5]` `rel_humidity` clamped to `[0.0, 1.0]`
/// `[6]` `dist_road_m / 2000.0` clamped to `[0.0, 1.0]`
/// `[7]` `dist_settlement_m / 2000.0` clamped to `[0.0, 1.0]`
pub fn build_feature_matrix(grid: &TerrainGrid, weather: &WeatherState) -> Array2<f32> {
    let n = grid.cells.len();
    let mut data = vec![0.0f32; n * FEATURE_COUNT];
    let temp_norm = clamp_finite((weather.ambient_temp_c - 5.0) / 35.0, 0.0, 1.0, 0.5);
    let rh_norm = clamp_finite(weather.rel_humidity, 0.0, 1.0, 0.3);

    for (i, cell) in grid.cells.iter().enumerate() {
        let base = i * FEATURE_COUNT;
        data[base] = clamp_finite(cell.elevation_m / 2600.0, 0.0, 1.0, 0.5);
        data[base + 1] = clamp_finite(cell.slope_rad / 1.0, 0.0, 1.0, 0.0);
        data[base + 2] = clamp_finite(cell.aspect_rad.cos(), -1.0, 1.0, 0.0);
        data[base + 3] = clamp_finite(cell.fuel_type.flammability_code(), 0.0, 1.0, 0.0);
        data[base + 4] = temp_norm;
        data[base + 5] = rh_norm;
        data[base + 6] = clamp_finite(cell.dist_road_m / 2000.0, 0.0, 1.0, 0.5);
        data[base + 7] = clamp_finite(cell.dist_settlement_m / 2000.0, 0.0, 1.0, 0.5);
    }

    Array2::from_shape_vec((n, FEATURE_COUNT), data)
        .unwrap_or_else(|_| Array2::zeros((n, FEATURE_COUNT)))
}

/// Trained L2-LogisticRegression weights from `scripts/preprocess_and_train.mjs`
/// on preprocessed 64x64 Nilgiris DEM + dry-season weather features.
pub const TRAINED_WEIGHTS: [f32; FEATURE_COUNT] = [
    0.045396, 0.149840, 0.128364, 1.295797, 0.662263, -0.805890, -0.041344, -0.057283,
];
pub const TRAINED_BIAS: f32 = 0.038619;

pub fn embedded_validation_metrics() -> ModelValidationMetrics {
    ModelValidationMetrics {
        model_type: "Runtime 8-feature propensity, validation unavailable".to_string(),
        ..Default::default()
    }
}

/// Deterministic pure-Rust inference using the trained & validated L2-LogisticRegression weights.
pub fn compute_pure_rust_fallback(features: &Array2<f32>) -> Vec<f32> {
    let rows = features.nrows();
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let fuel = features[[r, 3]];
        if fuel <= 0.0 {
            out.push(0.0);
            continue;
        }
        let mut logit = TRAINED_BIAS;
        for c in 0..FEATURE_COUNT {
            logit += TRAINED_WEIGHTS[c] * features[[r, c]];
        }
        let prob = 1.0 / (1.0 + (-logit).exp());
        out.push(clamp_finite(prob, 0.0, 1.0, 0.0));
    }
    out
}

/// Finds `onnxruntime.dll` via `ORT_DYLIB_PATH`, current directory, next to the
/// current executable, or on `PATH`.
fn find_onnxruntime_dll() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return Some(path);
        }
    }
    let cwd_dll = PathBuf::from("onnxruntime.dll");
    if cwd_dll.is_file() {
        return Some(cwd_dll);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let exe_dll = dir.join("onnxruntime.dll");
            if exe_dll.is_file() {
                return Some(exe_dll);
            }
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("onnxruntime.dll");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Holds an optional `ort` session and transparently falls back to pure-Rust scoring
/// with an explicit `PropensitySource` tag.
pub struct PropensityEngine {
    session: Option<Mutex<Session>>,
    model_path: PathBuf,
}

impl PropensityEngine {
    /// Attempts to load the ONNX model if both the model file and `onnxruntime.dll` exist.
    /// Never panics if the DLL or model is missing or malformed.
    pub fn load_or_fallback(model_path: impl AsRef<Path>) -> Self {
        let model_path = model_path.as_ref().to_path_buf();
        if !model_path.is_file() {
            tracing::warn!(
                path = %model_path.display(),
                "ONNX model not found; using pure-Rust fallback propensity"
            );
            return Self {
                session: None,
                model_path,
            };
        }
        let Some(dll_path) = find_onnxruntime_dll() else {
            tracing::warn!(
                "onnxruntime.dll not found on disk/PATH; using pure-Rust fallback propensity"
            );
            return Self {
                session: None,
                model_path,
            };
        };

        let path_clone = model_path.clone();
        let attempt = std::panic::catch_unwind(move || {
            let env = ort::init_from(&dll_path).ok()?.build().ok()?;
            let mut builder = Session::builder(&env).ok()?;
            builder.commit_from_file(&path_clone).ok()
        });

        match attempt {
            Ok(Some(session)) => {
                tracing::info!(path = %model_path.display(), "Loaded ONNX propensity model");
                Self {
                    session: Some(Mutex::new(session)),
                    model_path,
                }
            }
            Ok(None) => {
                tracing::warn!(
                    path = %model_path.display(),
                    "Failed to initialize ONNX session; using pure-Rust fallback"
                );
                Self {
                    session: None,
                    model_path,
                }
            }
            Err(_) => {
                tracing::warn!(
                    path = %model_path.display(),
                    "ONNX Runtime initialization panicked; using pure-Rust fallback"
                );
                Self {
                    session: None,
                    model_path,
                }
            }
        }
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn validation_metrics(&self) -> ModelValidationMetrics {
        // Accept metrics only for the exact fallback coefficients and feature schema.
        if self.session.is_none() {
            let path = self
                .model_path
                .parent()
                .unwrap_or_else(|| Path::new("assets/models"))
                .join("runtime8_weights.json");
            if let Some(metrics) = std::fs::read_to_string(path)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .filter(|v| v["schema"] == "runtime8_v1")
                .filter(|v| {
                    let weights = v["weights"].as_array();
                    weights.is_some_and(|w| {
                        w.len() == FEATURE_COUNT
                            && w.iter().zip(TRAINED_WEIGHTS).all(|(a, b)| {
                                a.as_f64().is_some_and(|x| (x as f32 - b).abs() < 1e-7)
                            })
                    }) && v["bias"]
                        .as_f64()
                        .is_some_and(|x| (x as f32 - TRAINED_BIAS).abs() < 1e-7)
                })
                .and_then(|v| {
                    serde_json::from_value::<ModelValidationMetrics>(v["metrics"].clone()).ok()
                })
            {
                return metrics;
            }
        }
        embedded_validation_metrics()
    }

    pub fn active_source(&self) -> PropensitySource {
        if self.session.is_some() {
            PropensitySource::OnnxPipeline
        } else {
            PropensitySource::PureRustFallback
        }
    }

    /// Runs batched propensity inference with strict shape-and-finiteness validation.
    /// Falls back cleanly to `PropensitySource::PureRustFallback` if ONNX execution fails.
    pub fn infer(&self, features: &Array2<f32>) -> PropensityResult {
        let start = Instant::now();
        let expected_rows = features.nrows();

        if let Some(session_mutex) = &self.session {
            if let Ok(mut session) = session_mutex.lock() {
                if let Some(scores) = Self::run_onnx_checked(&mut session, features, expected_rows)
                {
                    return PropensityResult {
                        scores,
                        source: PropensitySource::OnnxPipeline,
                        inference_ms: start.elapsed().as_secs_f32() * 1000.0,
                    };
                }
                tracing::warn!("ONNX inference failed shape/finiteness check; falling back");
            }
        }

        let scores = compute_pure_rust_fallback(features);
        PropensityResult {
            scores,
            source: PropensitySource::PureRustFallback,
            inference_ms: start.elapsed().as_secs_f32() * 1000.0,
        }
    }

    fn run_onnx_checked(
        session: &mut Session,
        features: &Array2<f32>,
        expected_rows: usize,
    ) -> Option<Vec<f32>> {
        let input_tensor = Tensor::from_array(features.clone()).ok()?;
        let outputs = session.run(ort::inputs![input_tensor]).ok()?;
        let out_val = outputs.values().next()?;
        let (_, view) = out_val.try_extract_tensor::<f32>().ok()?;
        if view.len() != expected_rows || (expected_rows == NUM_CELLS && view.len() != NUM_CELLS) {
            return None;
        }
        let mut out = Vec::with_capacity(expected_rows);
        for &v in view {
            if !v.is_finite() {
                return None;
            }
            out.push(v.clamp(0.0, 1.0));
        }
        Some(out)
    }
}

/// Pure-Rust `rustfft` acoustic crackle detector.
///
/// Uses `16 kHz` mono PCM, `512`-point Hann-windowed FFT, `256`-sample hop,
/// `59` complete frames (no edge padding) averaged per `0.975 s` (`15,600`-sample) window.
/// Energy ratio = `E(2.0–7.5 kHz) / E(50–400 Hz)`.
/// Triggered when `M = 3` of `N = 5` consecutive windows have `ratio >= 2.5`.
pub struct CrackleDetector {
    window: [f32; FFT_SIZE],
    low_bin_start: usize,
    low_bin_end: usize,
    high_bin_start: usize,
    high_bin_end: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl Default for CrackleDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl CrackleDetector {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let mut window = [0.0f32; FFT_SIZE];
        let denom = (FFT_SIZE - 1) as f32;
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * (i as f32) / denom).cos());
        }

        let bin_hz = SAMPLE_RATE_HZ as f32 / FFT_SIZE as f32; // 31.25 Hz per bin
        let low_bin_start = (50.0 / bin_hz).ceil() as usize;
        let low_bin_end = (400.0 / bin_hz).floor() as usize;
        let high_bin_start = (2000.0 / bin_hz).ceil() as usize;
        let high_bin_end = (7500.0 / bin_hz).floor().min((FFT_SIZE / 2) as f32) as usize;

        Self {
            window,
            low_bin_start,
            low_bin_end,
            high_bin_start,
            high_bin_end,
            fft,
        }
    }

    /// Computes `(crackle_ratio, frames_processed)` for a single window with NO edge padding.
    /// For a `15,600`-sample window, `frames_processed` is exactly `59`.
    pub fn window_ratio(&self, pcm_16khz: &[f32]) -> (f32, usize) {
        if pcm_16khz.len() < FFT_SIZE {
            return (0.0, 0);
        }

        let mut buffer = [Complex::<f32>::new(0.0, 0.0); FFT_SIZE];
        let mut low_energy_sum = 0.0f64;
        let mut high_energy_sum = 0.0f64;
        let mut frames = 0usize;

        let mut offset = 0usize;
        while offset + FFT_SIZE <= pcm_16khz.len() {
            for i in 0..FFT_SIZE {
                let s = pcm_16khz[offset + i];
                let sample = if s.is_finite() { s } else { 0.0 };
                buffer[i] = Complex::new(sample * self.window[i], 0.0);
            }
            self.fft.process(&mut buffer);

            for bin in &buffer[self.low_bin_start..=self.low_bin_end] {
                low_energy_sum += bin.norm_sqr() as f64;
            }
            for bin in &buffer[self.high_bin_start..=self.high_bin_end] {
                high_energy_sum += bin.norm_sqr() as f64;
            }

            frames += 1;
            offset += HOP_SIZE;
        }

        if frames == 0 {
            return (0.0, 0);
        }

        let avg_low = (low_energy_sum / frames as f64).max(1e-9);
        let avg_high = high_energy_sum / frames as f64;
        let ratio = (avg_high / avg_low) as f32;
        (if ratio.is_finite() { ratio } else { 0.0 }, frames)
    }

    /// Returns `(triggered, latest_ratio)` where triggered is true iff at least
    /// `M = 3` of the last `N = 5` windows exceed `CRACKLE_RATIO_THRESHOLD (2.5)`.
    pub fn evaluate_m_of_n(&self, window_ratios: &[f32]) -> (bool, f32) {
        let start = window_ratios.len().saturating_sub(CRACKLE_N_WINDOWS);
        let slice = &window_ratios[start..];
        let hits = slice
            .iter()
            .filter(|&&r| r.is_finite() && r >= CRACKLE_RATIO_THRESHOLD)
            .count();
        let latest = slice.last().copied().unwrap_or(0.0);
        (hits >= CRACKLE_M_REQUIRED, latest)
    }
}

/// Generates a deterministic synthetic `15,600`-sample `16 kHz` window containing
/// broadband crackle impulses (used for unit tests and simulated acoustic nodes).
pub fn synthetic_crackle_window(active: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; WINDOW_SAMPLES];
    let sr = SAMPLE_RATE_HZ as f32;
    for (i, sample) in out.iter_mut().enumerate() {
        let t = i as f32 / sr;
        let wind_hum = 0.05 * (2.0 * std::f32::consts::PI * 180.0 * t).sin();
        if active {
            // High-frequency crackle bursts (3.8 kHz + 5.2 kHz)
            let burst = if (i % 120) < 18 { 0.85 } else { 0.20 };
            let hf = burst
                * (0.6 * (2.0 * std::f32::consts::PI * 3800.0 * t).sin()
                    + 0.4 * (2.0 * std::f32::consts::PI * 5200.0 * t).sin());
            *sample = wind_hum + hf;
        } else {
            *sample = wind_hum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{FuelClass, GridCell, SUBTILE_CRS};

    #[test]
    fn feature_matrix_clamped_ranges() {
        let grid = TerrainGrid {
            width: 2,
            height: 1,
            cell_size_m: 50.0,
            crs: SUBTILE_CRS.to_string(),
            cells: vec![
                GridCell {
                    elevation_m: 9999.0,
                    slope_rad: 5.0,
                    aspect_rad: 0.0,
                    fuel_type: FuelClass::Lantana,
                    dist_road_m: -50.0,
                    dist_settlement_m: 9000.0,
                    corridor_priority: 0.4,
                    lantana_adjacent: false,
                },
                GridCell {
                    elevation_m: f32::NAN,
                    slope_rad: f32::INFINITY,
                    aspect_rad: std::f32::consts::PI,
                    fuel_type: FuelClass::Water,
                    dist_road_m: 1000.0,
                    dist_settlement_m: 500.0,
                    corridor_priority: 0.4,
                    lantana_adjacent: false,
                },
            ],
        };
        let weather = WeatherState {
            wind_speed_kmh: 20.0,
            wind_dir_deg: 0.0,
            ambient_temp_c: 100.0,
            rel_humidity: -0.5,
        };
        let mat = build_feature_matrix(&grid, &weather);
        assert_eq!(mat.shape(), &[2, 8]);
        for r in 0..2 {
            for c in 0..8 {
                let v = mat[[r, c]];
                assert!(v.is_finite(), "feature [{r},{c}] not finite");
                if c == 2 {
                    assert!((-1.0..=1.0).contains(&v));
                } else {
                    assert!(
                        (0.0..=1.0).contains(&v),
                        "feature [{r},{c}]={v} out of range"
                    );
                }
            }
        }
        assert_eq!(mat[[0, 3]], FuelClass::Lantana.flammability_code());
        assert_eq!(mat[[1, 3]], FuelClass::Water.flammability_code());
    }

    #[test]
    fn fallback_propensity_is_bounded_and_labeled() {
        let grid = TerrainGrid {
            width: 2,
            height: 2,
            cell_size_m: 50.0,
            crs: SUBTILE_CRS.to_string(),
            cells: vec![
                GridCell {
                    fuel_type: FuelClass::Water,
                    ..Default::default()
                },
                GridCell {
                    fuel_type: FuelClass::Shola,
                    ..Default::default()
                },
                GridCell {
                    fuel_type: FuelClass::Grassland,
                    ..Default::default()
                },
                GridCell {
                    fuel_type: FuelClass::Lantana,
                    ..Default::default()
                },
            ],
        };
        let mat = build_feature_matrix(&grid, &WeatherState::default());
        let engine = PropensityEngine::load_or_fallback("nonexistent_model.onnx");
        let res = engine.infer(&mat);
        assert_eq!(res.source, PropensitySource::PureRustFallback);
        assert_eq!(res.scores.len(), 4);
        assert_eq!(res.scores[0], 0.0); // Water
        assert!(res.scores[3] > res.scores[1]); // Lantana > Shola
        assert!(res
            .scores
            .iter()
            .all(|s| s.is_finite() && (0.0..=1.0).contains(s)));
    }

    #[test]
    fn fft_processes_exact_59_complete_frames_and_triggers_m_of_n() {
        let detector = CrackleDetector::new();
        let active_win = synthetic_crackle_window(true);
        let quiet_win = synthetic_crackle_window(false);

        let (active_ratio, active_frames) = detector.window_ratio(&active_win);
        let (quiet_ratio, quiet_frames) = detector.window_ratio(&quiet_win);

        assert_eq!(active_frames, COMPLETE_FRAMES_PER_WINDOW);
        assert_eq!(quiet_frames, COMPLETE_FRAMES_PER_WINDOW);
        assert!(
            active_ratio >= CRACKLE_RATIO_THRESHOLD,
            "active_ratio={active_ratio}"
        );
        assert!(
            quiet_ratio < CRACKLE_RATIO_THRESHOLD,
            "quiet_ratio={quiet_ratio}"
        );

        let (trig_yes, _) =
            detector.evaluate_m_of_n(&[0.2, active_ratio, 0.3, active_ratio, active_ratio]);
        let (trig_no, _) =
            detector.evaluate_m_of_n(&[0.2, active_ratio, 0.3, quiet_ratio, active_ratio]);
        assert!(trig_yes);
        assert!(!trig_no);
    }
}
