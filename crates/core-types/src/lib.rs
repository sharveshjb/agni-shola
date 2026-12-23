//! Zero-I/O shared domain types, constants, DTOs, and traits for AGNI-SHOLA.
//!
//! DISCLAIMER: All constants, fuel codes, and spread parameters are illustrative,
//! uncalibrated hackathon simulation values — NOT operational fire-behavior data.

use serde::{Deserialize, Serialize};

pub const GRID_W: usize = 64;
pub const GRID_H: usize = 64;
pub const CELL_SIZE_M: f32 = 100.0;
pub const SIM_INTERVAL_MIN: f32 = 10.0;
pub const NUM_CELLS: usize = GRID_W * GRID_H;
pub const MAX_WS_CELLS: usize = 4096;
pub const FIRELINE_BUDGET_MIN: f32 = 40.0;
pub const SUBTILE_CRS: &str = "EPSG:32643";
pub const CELL_HECTARES: f32 = (CELL_SIZE_M * CELL_SIZE_M) / 10_000.0; // 1.0 ha

/// Illustrative Nilgiris ecological & land-cover fuel classes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FuelClass {
    Water = 0,
    Road = 1,
    Settlement = 2,
    Shola = 3,
    Grassland = 4,
    Acacia = 5,
    Eucalyptus = 6,
    Lantana = 7,
}

impl FuelClass {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Water,
            1 => Self::Road,
            2 => Self::Settlement,
            3 => Self::Shola,
            4 => Self::Grassland,
            5 => Self::Acacia,
            6 => Self::Eucalyptus,
            7 => Self::Lantana,
            _ => Self::Grassland,
        }
    }

    /// Arbitrary toy numeric encoding used as feature `[3]` in the 8-feature propensity pipeline.
    #[inline]
    pub const fn flammability_code(self) -> f32 {
        match self {
            Self::Water => 0.0,
            Self::Road => 0.0,
            Self::Settlement => 0.10,
            Self::Shola => 0.15,
            Self::Grassland => 0.75,
            Self::Acacia => 0.80,
            Self::Eucalyptus => 0.85,
            Self::Lantana => 0.90,
        }
    }

    /// Uncalibrated per-tick (`Δt = 1.0 min`) base spread probability.
    #[inline]
    pub const fn base_spread_prob(self) -> f32 {
        match self {
            Self::Water => 0.0,
            Self::Road => 0.02,
            Self::Settlement => 0.08,
            Self::Shola => 0.06,
            Self::Grassland => 0.45,
            Self::Acacia => 0.40,
            Self::Eucalyptus => 0.50,
            Self::Lantana => 0.55,
        }
    }

    /// Simulated crew-minutes to cut a fireline through this cell.
    /// Strictly `> 0` for all cuttable classes (`is_cuttable() == true`).
    #[inline]
    pub const fn cut_cost_min(self) -> f32 {
        match self {
            Self::Grassland => 2.0,
            Self::Lantana => 4.0,
            Self::Acacia => 5.0,
            Self::Eucalyptus => 6.0,
            Self::Water | Self::Road | Self::Settlement | Self::Shola => 0.0,
        }
    }

    /// True only for `{Grassland, Lantana, Acacia, Eucalyptus}`.
    #[inline]
    pub const fn is_cuttable(self) -> bool {
        matches!(
            self,
            Self::Grassland | Self::Lantana | Self::Acacia | Self::Eucalyptus
        )
    }

    /// Illustrative low-fuel simulation anchor classes (never guaranteed real safety zones).
    #[inline]
    pub const fn is_anchor(self) -> bool {
        matches!(self, Self::Water | Self::Road | Self::Shola)
    }

    /// Crown/intense-spotting fuel classes used in stretch ember spotting.
    #[inline]
    pub const fn is_crown_fuel(self) -> bool {
        matches!(self, Self::Eucalyptus | Self::Acacia | Self::Lantana)
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Water => "Water",
            Self::Road => "Road",
            Self::Settlement => "Settlement",
            Self::Shola => "Shola",
            Self::Grassland => "Grassland",
            Self::Acacia => "Acacia",
            Self::Eucalyptus => "Eucalyptus",
            Self::Lantana => "Lantana",
        }
    }
}

/// Identifies whether the susceptibility prior came from live ONNX Runtime inference
/// or the deterministic pure-Rust fallback formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropensitySource {
    OnnxPipeline,
    PureRustFallback,
}

impl PropensitySource {
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::OnnxPipeline => "Demo ONNX Propensity Score (Uncalibrated Pipeline)",
            Self::PureRustFallback => "Pure-Rust Fallback Propensity — ONNX Bypassed",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GridCell {
    pub elevation_m: f32,
    pub slope_rad: f32,
    pub aspect_rad: f32,
    pub fuel_type: FuelClass,
    pub dist_road_m: f32,
    pub dist_settlement_m: f32,
    pub corridor_priority: f32,
    pub lantana_adjacent: bool,
}

impl Default for GridCell {
    fn default() -> Self {
        Self {
            elevation_m: 1600.0,
            slope_rad: 0.0,
            aspect_rad: 0.0,
            fuel_type: FuelClass::Grassland,
            dist_road_m: 500.0,
            dist_settlement_m: 1200.0,
            corridor_priority: 0.4,
            lantana_adjacent: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainGrid {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub crs: String,
    pub cells: Vec<GridCell>,
}

impl TerrainGrid {
    #[inline]
    pub fn in_bounds(&self, x: usize, y: usize) -> bool {
        x < self.width && y < self.height
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> Option<usize> {
        if self.in_bounds(x, y) {
            let i = y * self.width + x;
            if i < self.cells.len() {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    pub fn cell(&self, x: usize, y: usize) -> Option<&GridCell> {
        self.idx(x, y).and_then(|i| self.cells.get(i))
    }

    pub fn to_dto(&self) -> TerrainGridDto {
        TerrainGridDto {
            width: self.width,
            height: self.height,
            cell_size_m: self.cell_size_m,
            crs: self.crs.clone(),
            elevation: self.cells.iter().map(|c| c.elevation_m).collect(),
            fuel_type: self.cells.iter().map(|c| c.fuel_type.as_u8()).collect(),
            corridor_priority: self.cells.iter().map(|c| c.corridor_priority).collect(),
            lantana_adjacent: self.cells.iter().map(|c| c.lantana_adjacent).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainGridDto {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub crs: String,
    pub elevation: Vec<f32>,
    pub fuel_type: Vec<u8>,
    pub corridor_priority: Vec<f32>,
    pub lantana_adjacent: Vec<bool>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WeatherState {
    pub wind_speed_kmh: f32,
    pub wind_dir_deg: f32,
    pub ambient_temp_c: f32,
    pub rel_humidity: f32,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            wind_speed_kmh: 18.0,
            wind_dir_deg: 45.0,
            ambient_temp_c: 26.0,
            rel_humidity: 0.30,
        }
    }
}

impl WeatherState {
    /// Maps atmospheric relative humidity `[0, 1]` to fine-fuel moisture `[0.05, 0.40]`.
    #[inline]
    pub fn fine_fuel_moisture_from_rh(rel_humidity_eff: f32) -> f32 {
        let rh = if rel_humidity_eff.is_finite() {
            rel_humidity_eff.clamp(0.0, 1.0)
        } else {
            0.30
        };
        (0.05 + 0.35 * rh).clamp(0.05, 0.40)
    }

    #[inline]
    pub fn fine_fuel_moisture(&self) -> f32 {
        Self::fine_fuel_moisture_from_rh(self.rel_humidity)
    }

    /// Moisture damping factor `η_m = exp(-3.0 * m_f)`.
    #[inline]
    pub fn moisture_damping(rel_humidity_eff: f32) -> f32 {
        (-3.0 * Self::fine_fuel_moisture_from_rh(rel_humidity_eff)).exp()
    }

    pub fn sanitized(mut self) -> Self {
        self.wind_speed_kmh = if self.wind_speed_kmh.is_finite() {
            self.wind_speed_kmh.clamp(0.0, 120.0)
        } else {
            18.0
        };
        self.wind_dir_deg = if self.wind_dir_deg.is_finite() {
            self.wind_dir_deg.rem_euclid(360.0)
        } else {
            45.0
        };
        self.ambient_temp_c = if self.ambient_temp_c.is_finite() {
            self.ambient_temp_c.clamp(-5.0, 55.0)
        } else {
            26.0
        };
        self.rel_humidity = if self.rel_humidity.is_finite() {
            self.rel_humidity.clamp(0.0, 1.0)
        } else {
            0.30
        };
        self
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FogModeConfig {
    pub enabled: bool,
    pub visibility_dropout: f32,
    pub humidity_spike: f32,
    pub comms_blackout: bool,
    pub z_fog_base_m: f32,
    pub z_fog_top_m: f32,
    pub acoustic_enabled: bool,
}

impl Default for FogModeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            visibility_dropout: 0.60,
            humidity_spike: 0.25,
            comms_blackout: false,
            z_fog_base_m: 1600.0,
            z_fog_top_m: 2100.0,
            acoustic_enabled: true,
        }
    }
}

impl FogModeConfig {
    pub fn sanitized(mut self) -> Self {
        self.visibility_dropout = if self.visibility_dropout.is_finite() {
            self.visibility_dropout.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.humidity_spike = if self.humidity_spike.is_finite() {
            self.humidity_spike.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base = if self.z_fog_base_m.is_finite() {
            self.z_fog_base_m.clamp(0.0, 3500.0)
        } else {
            1600.0
        };
        let top = if self.z_fog_top_m.is_finite() {
            self.z_fog_top_m.clamp(0.0, 3500.0)
        } else {
            2100.0
        };
        self.z_fog_base_m = base.min(top);
        self.z_fog_top_m = base.max(top);
        self
    }

    #[inline]
    pub fn in_fog_band(&self, elevation_m: f32) -> bool {
        self.enabled && elevation_m >= self.z_fog_base_m && elevation_m <= self.z_fog_top_m
    }

    #[inline]
    pub fn effective_humidity(&self, base_rh: f32, elevation_m: f32) -> f32 {
        let base = if base_rh.is_finite() { base_rh } else { 0.30 };
        if self.in_fog_band(elevation_m) {
            (base + self.humidity_spike).clamp(0.0, 1.0)
        } else {
            base.clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioMeta {
    pub id: String,
    pub name: String,
    pub description: String,
    pub wind_speed_kmh: f32,
    pub wind_dir_deg: f32,
    pub ambient_temp_c: f32,
    pub rel_humidity: f32,
    pub ignitions: Vec<[f32; 3]>,
    pub fog: FogModeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDto {
    pub id: String,
    pub kind: String,
    pub x: usize,
    pub y: usize,
    pub status: String,
    pub path: Vec<[usize; 2]>,
    pub capacity: f32,
    pub max_capacity: f32,
    pub cooldown_ticks: u32,
    pub travel_distance_m: f32,
    pub cells_suppressed: u32,
    pub lines_cut: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertDto {
    pub level: String,
    pub msg: String,
}

/// Non-directional circular acoustic node trigger.
/// Deliberately contains NO bearing, angle, or triangulation fields.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AcousticTrigger {
    pub node_id: u16,
    pub x: usize,
    pub y: usize,
    pub radius_m: f32,
    pub crackle_ratio: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TacticalAction {
    Ignite {
        x: u16,
        y: u16,
        intensity: f32,
    },
    CutFireline {
        x: u16,
        y: u16,
    },
    SetFog {
        enabled: bool,
    },
    WeatherUpdate {
        wind_speed_kmh: f32,
        wind_dir_deg: f32,
        rel_humidity: f32,
    },
}

/// Compact comms-blackout sync event sorted by `(sim_tick, lamport_ts, node_id)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TacticalDelta {
    pub sim_tick: u32,
    pub lamport_ts: u64,
    pub node_id: u16,
    pub action: TacticalAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryDto {
    pub sim_time_min: f32,
    pub inference_ms: f32,
    pub mc_rollouts_per_sec: f32,
    pub memory_mb: f32,
    pub fog_mode: bool,
    pub comms_blackout: bool,
    pub propensity_source: PropensitySource,
    pub propensity_label: String,
    pub fine_fuel_moisture: f32,
    pub fireline_budget_used_min: f32,
    pub fireline_budget_total_min: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MetricsDto {
    pub hectares_burned_protected: f32,
    pub hectares_burned_uncontrolled: f32,
    pub hectares_saved: f32,
    pub containment_pct: f32,
    pub spread_reduction_pct: f32,
    pub containment_time_min: Option<f32>,
    pub baseline_containment_time_min: Option<f32>,
    pub total_travel_distance_m: f32,
    pub resource_consumption_pct: f32,
    pub retardant_used_units: f32,
    pub firebreaks_cut_count: usize,
    pub head_attack_burned_ha: f32,
    pub burned_delta_ha: f32,
    pub head_attack_containment_time_min: Option<f32>,
    pub containment_delta_min: Option<f32>,
    pub head_attack_resource_units: f32,
    pub resource_delta_units: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DataQualityReport {
    pub dataset_source: String,
    pub raw_elevation_cells: usize,
    pub output_grid_cells: usize,
    pub missing_values_imputed: usize,
    pub duplicates_removed: usize,
    pub outliers_clamped: usize,
    pub weather_records_integrated: usize,
    pub historical_seasons_integrated: usize,
    pub landmarks_projected: usize,
    pub elev_min_m: f32,
    pub elev_max_m: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelValidationMetrics {
    pub model_type: String,
    pub train_samples: usize,
    pub val_samples: usize,
    pub auroc: f32,
    pub accuracy: f32,
    pub precision: f32,
    pub recall: f32,
    pub f1_score: f32,
    pub brier_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RothermelMetricsDto {
    pub max_ros_m_min: f32,
    pub max_intensity_kw_m: f32,
    pub max_flame_len_m: f32,
    pub length_to_breadth: f32,
    pub suppression_class: String,
    pub contiguous_line_m: f32,
}

impl Default for RothermelMetricsDto {
    fn default() -> Self {
        Self {
            max_ros_m_min: 0.0,
            max_intensity_kw_m: 0.0,
            max_flame_len_m: 0.0,
            length_to_breadth: 1.0,
            suppression_class: "Non-Burnable".to_string(),
            contiguous_line_m: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsTickFrame {
    pub tick: u64,
    pub telemetry: TelemetryDto,
    pub metrics: MetricsDto,
    pub rothermel: RothermelMetricsDto,
    pub propensity_source: PropensitySource,
    pub propensity_label: String,
    pub burn_prob_sparse: Vec<[f32; 3]>,
    pub entropy_sparse: Vec<[f32; 3]>,
    pub active_fires: Vec<[usize; 2]>,
    pub firebreaks: Vec<[usize; 2]>,
    pub acoustic_triggers: Vec<AcousticTrigger>,
    pub agents: Vec<AgentDto>,
    pub alerts: Vec<AlertDto>,
}

/// Abstraction for terrain providers (e.g., Nilgiris sub-tile loader or synthetic fallback).
pub trait TerrainDataSource: Send + Sync {
    fn load_terrain(&self) -> Result<TerrainGrid, CoreError>;
}

/// Abstraction for runtime sensor/acoustic trigger feeds.
pub trait SensorStream: Send + Sync {
    fn poll_acoustic_triggers(&self, active_fires: &[[usize; 2]]) -> Vec<AcousticTrigger>;
}

/// Shared error type for core domain operations.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("invalid grid dimensions: expected {expected}, got {actual}")]
    InvalidGridSize { expected: usize, actual: usize },
    #[error("I/O error: {0}")]
    Io(String),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("inference error: {0}")]
    Inference(String),
    #[error("storage error: {0}")]
    Storage(String),
}
