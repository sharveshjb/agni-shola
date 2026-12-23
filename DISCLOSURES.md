# AGNI-SHOLA — Disclosures, Licenses & Prototype Limitations

> **Simulation Prototype Disclaimer:** AGNI-SHOLA is a 24-hour hackathon simulation prototype. It is **not** a calibrated physical fire-behavior model, **not** validated against Nilgiris field observations, and **not** operational firefighting or life-safety software.

## 1. Open-Source Rust Dependencies (Pinned Workspace)

| Crate | Version | Purpose | License |
| :--- | :--- | :--- | :--- |
| `axum` | `0.8.9` | HTTP REST + WebSocket server (`ws` feature) | MIT |
| `tokio` | `1.54.2` | Async runtime | MIT |
| `tower-http` | `0.7.1` | CORS middleware | MIT |
| `serde` / `serde_json` | `1.0.230` / `1.0.157` | JSON serialization / DTOs | MIT / Apache-2.0 |
| `rayon` | `1.12.0` | Parallel `N = 128` Monte Carlo rollouts | MIT / Apache-2.0 |
| `ndarray` | `0.17.2` | Feature tensor container `[65536, 8]` | MIT / Apache-2.0 |
| `ort` | `2.0.0-rc.15` (`load-dynamic`) | Optional CPU ONNX Runtime inference | MIT / Apache-2.0 |
| `rusqlite` | `0.44.0` (`bundled`) | Embedded SQLite (WAL mode) persistence | MIT |
| `rand` / `rand_xoshiro` | `0.10.5` / `0.8.2` | Per-rollout PRNG (`Xoshiro256PlusPlus`) | MIT / Apache-2.0 |
| `rustfft` | `6.4.1` | Pure-Rust `512`-pt Hann FFT crackle trigger | MIT / Apache-2.0 |
| `rust-embed` | `8.14.0` | Embeds `ui/dist/index.html` into the binary | MIT |
| `tracing` / `tracing-subscriber` | `0.1.44` / `0.3.23` | Structured logging | MIT |
| `thiserror` | `2.0.21` | Error definitions | MIT / Apache-2.0 |

## 2. Models & Runtime Transparency

### PS1 Blackout pipeline status

- `scripts/preprocess_ps1_datasets.mjs` reads `terrain.csv`, `weather.csv`, `resources.csv`, and `historical_transitions.csv` under `assets/datasets/ps1_blackout/`. It trains a **five-feature** logistic regression from `historical_transitions.csv` and writes `propensity_weights.json` and `validation_metrics.json`.
- The separate runtime path in `crates/ai-engine` builds an **eight-feature** matrix and uses its own embedded eight-feature weights/ONNX artifact. The PS1 five-feature weights are not wired into that inference path. Do not attribute the PS1 metrics to the runtime eight-feature model.
- The checked-in PS1 metrics use a deterministic random 80/20 row split: AUROC `0.8108`, accuracy `0.8067`, precision `0.9024`, recall `0.0755`, F1 `0.1394`, and Brier `0.1329`. At the current `0.5` threshold recall is low. The split is not grouped by scenario/time, so it may not measure performance on unseen scenarios.
- `GET /api/blackout/report` replays available PS1 thermal/weather evidence at each checkpoint using `available_step <= cutoff_step`, computes CAL01 active, cumulative affected, and new-spread 30/60-minute metrics, and includes blind predictions without blind scores. `GET /api/blackout/predictions.csv` exports BLIND01/BLIND02 cell probabilities. Event time is not used to admit packets. The forecast is a transparent heuristic benchmark baseline and must not be called calibrated AI.
- The supplied `calibration_truth.csv` contains CAL01 labels only. Blind truth must only be used when authorized evaluation labels are supplied after predictions are submitted. The CSV route is an artifact export, not proof of event submission.

- **Runtime propensity (`crates/ai-engine`):** The eight-feature fallback uses embedded coefficients. PS1 five-feature metrics in `validation_metrics.json` do not validate it. Runtime metrics are returned only when a `runtime8_weights.json` artifact matches the embedded coefficients and schema. ONNX validation is unavailable.
- **Fallback Labeling:** When `onnxruntime.dll` (required by `ort` `load-dynamic` on `x86_64-pc-windows-gnu`) or the `.onnx` artifact is missing or fails shape/finiteness validation, `ai-engine` automatically falls back to a deterministic pure-Rust heuristic formula and switches the UI badge from `"Demo ONNX Propensity Score (Uncalibrated Pipeline)"` to `"Pure-Rust Fallback Propensity — ONNX Bypassed"`.
- **Windows Runtime Requirement (ONNX path):** Microsoft Visual C++ 2015–2022 Redistributable (`vcruntime140.dll`, `msvcp140.dll`) and `onnxruntime.dll` next to the executable.

## 3. Datasets & Synthetic Terrain

- **Terrain & Core Datasets (`data-store`):** `NilgirisTerrainSource` loads the preprocessed `64×64` (`100 m` cell, `6.4 km × 6.4 km`, EPSG:32643 reference) `assets/datasets/nilgiris_subtile.bin` generated from `ooty_doddabetta_elev.json`, `real_maps_meta.json`, `live_weather.json`, and `historical_fires.json` (or preprocesses them on the fly in Rust with missing-value imputation, outlier clamping, and landmark deduplication). Synthetic terrain is used only as a last-resort fallback if dataset files are missing.
- **Acoustic Trigger (`ai-engine`):** Pure-Rust `rustfft` crackle trigger (`16 kHz` mono, `512`-pt Hann window, `256`-sample hop, `59` complete frames per `0.975 s` window, no edge padding, `E(2.0–7.5 kHz) / E(50–400 Hz) >= 2.5`, `M = 3` of `N = 5`). Emits **non-directional** circular node-radius triggers only (no bearing estimation or triangulation).

## 4. Uncalibrated Simulation Parameters

All CA coefficients are illustrative demo parameters and must **not** be treated as physical constants:
- Per-tick base spread probabilities: `Water=0.0, Road=0.02, Settlement=0.08, Shola=0.06, Grassland=0.45, Acacia=0.40, Eucalyptus=0.50, Lantana=0.55`
- Arbitrary toy flammability feature codes (`[3]`): `Water=0.0, Road=0.0, Settlement=0.10, Shola=0.15, Grassland=0.75, Acacia=0.80, Eucalyptus=0.85, Lantana=0.90`
- Moisture mapping: `m_f = clamp(0.05 + 0.35 * rel_humidity_eff, 0.05, 0.40)`, `η_m = exp(-3.0 * m_f)`
- Shola moisture damping: fixed-point `m_shola` (`1000`, `saturating_sub`, `0.15×` damping while `> 0`)
- Winter frost-cure modifier: `1.35×` on `Grassland` above `1800 m`
- Orographic wind deflection: `g_ref = 0.6`, `alpha_deflect = 0.45`, `beta_thermal = +4.0` (clear) / `-5.0` (fog)
- Fireline cut costs (`min`): `Grassland=2, Lantana=4, Acacia=5, Eucalyptus=6`, budget `B_cut = 40.0 min`


## Blackout model

The two-stage logistic and gradient boosting blend is fitted on CAL01. The API reports CAL01 metrics as in-sample. The checked-in cross-validation metrics describe the raw model heads on held-out CAL01 checkpoints. They do not validate the current probability constraints or generalization to blind scenarios. Model selection used the same checkpoints. The dispatch replay samples a starting state from the forecasts and compares policies using paired draws. See [the compliance document](docs/BLACKOUT_COMPLIANCE.md) for the evidence rules and limitations. Synthetic benchmark only.
