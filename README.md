# AGNI-SHOLA

For the current PS 01 Blackout workflow, see [Blackout compliance and verification](docs/BLACKOUT_COMPLIANCE.md). It describes the forecast export, dispatch replay, paired baseline, and remaining limitations.

Offline-capable wildfire simulation and decision-support prototype for Ooty Hacks 2026 Mission 01, **The Fireline**, with a documented dataset pipeline for the **The Blackout** bonus mission.

> **Synthetic benchmark/demo only.** Outputs are not calibrated, do not establish safe operational decisions, and must not be used for real firefighting or life-safety decisions.

## Mission requirements and current scope

The supplied brief requires a 64 × 64 grid, 100 m cells, 10-minute simulation steps, offline core operation, data preprocessing, predictive modelling, simulation, multi-unit coordination, resource optimisation, interactive visualisation, and baseline-versus-optimised evaluation. The Blackout bonus additionally requires CAL01 development and blind evaluation on BLIND01/BLIND02 using only packets available at each checkpoint, with active, cumulative affected, and new-spread forecasts over 30 and 60 minutes.

This archive contains the Fireline simulation UI and engine, PS1 dataset preprocessing, and a Blackout forecaster (`crates/api-server/src/blackout.rs`, trained by `scripts/blackout_train.py`).

**Blackout V2 pipeline.** Only packets with `available_step <= cutoff` are admitted. Rows are cleaned (blank and `-999` values, duplicate packet ids, "fraction" values that are really percentages, out-of-range thermal and weather artefacts, km/h vs m/s, `quality_hint`, and `temp_c`) and every dropped row is counted in `GET /api/blackout/report` under `data_quality`. The hidden state is reconstructed using `quality_hint` × multi-timescale recency weighting (`decay_fast = 2.0`, `decay_slow = 6.0`), circular mean for `wind_from_deg`, isotropic and upwind directional pooling, source-disagreement (`conflicting_cells`), and Rothermel-proxy terrain/weather interactions. A two-stage **L2-LogisticRegression + compact GBDT blend** (`88.4 KB` JSON, executed in 100% pure Rust with zero runtime Python) predicts active burning and affected-so-far, then front-aware 30 and 60 minute new-spread (with `dist_front`, `edge_up`, and `ent_pa` uncertainty) plus cumulative affected at both horizons. `GET /api/blackout/predictions.csv` exports BLIND01/BLIND02 probabilities (also pre-generated and verified at `assets/datasets/ps1_blackout/blind_predictions.csv`, 40,960 rows).

**How good is it (CAL01, strict leak-free leave-one-checkpoint-out CV, `assets/models/blackout_cv_metrics.json`).** No global `source_weights` are fitted across held-out checkpoints:
- **`active_now`:** AUROC **0.8672** (up from 0.8264), AP **0.3374**, Brier **0.0570**, best-F1 **0.4218** (up from 0.3886)
- **`affected_now`:** AUROC **0.9663**, AP **0.9415**, Brier **0.0653**, best-F1 **0.8827** (up from 0.8783)
- **`new_30m`:** AUROC **0.8505** (up from 0.8242), AP **0.1654**, Brier **0.0409**, best-F1 **0.2524** (up from 0.2506)
- **`new_60m`:** AUROC **0.8597** (up from 0.8275), AP **0.2788**, Brier **0.0695**, best-F1 **0.3946** (up from 0.3629)

Weights and trees are fitted on CAL01 only, so CAL01 numbers in the live report are *in-sample*; `blackout_cv_metrics.json` is the honest out-of-sample file. It tests unseen *times* in the same scenario, not unseen scenarios, and BLIND labels are not supplied, so no blind score exists.

### Official PS01 / Blackout Rule Compliance
| Rule | Status & Evidence |
| :--- | :--- |
| `64 × 64` grid, `100 m` cell, `10 min` step | Verified (`core-types/src/lib.rs`, `/api/health`) |
| Supplied datasets match official files | All 10 CSVs verified byte-for-byte text match (ignoring CRLF) against supplied package |
| CAL01 dev, BLIND01/BLIND02 at supplied checkpoints | Checkpoints `18, 30, 42, 54, 66` processed; 40,960 rows exported to `assets/datasets/ps1_blackout/blind_predictions.csv` |
| Strict `available_step <= cutoff_step` causality | Enforced in `blackout.rs` & `blackout_features.py`; covered by `late_arriving_packets_cannot_leak_into_a_checkpoint` |
| Existing units (`U1–U6`) unchanged | Speed, start cell, capacity, cooldown match `core_reference/resources.csv` |
| Offline core execution | Verified with live `target/release/api-server.exe` — zero network calls or Python required at runtime |
| Forecast targets & monotone invariants | Active, cumulative affected, and new spread (+30/+60 min) all in `[0, 1]`, `new_60 >= new_30`, `cum_60 >= cum_30 >= aff_now`, zero NaNs |

## Data and model pipeline

Run the reproducible PS1 preprocessing and training scripts from the repository root (Node.js for terrain/transitions, Python with numpy, pandas and scikit-learn for Blackout):

```powershell
node scripts/preprocess_ps1_datasets.mjs
python3 scripts/blackout_train.py        # writes assets/models/blackout_*.json
python3 scripts/validate_transitions.py  # scenario-grouped validation
```

The script reads `assets/datasets/ps1_blackout/core_reference/terrain.csv`, `weather.csv`, `resources.csv`, and `historical_transitions.csv`. It writes the 64 × 64 terrain grid, weather summary, resource JSON, data quality report, trained five-feature propensity weights, and validation metrics. The five features are fuel density, moisture, normalized slope, normalized wind toward target, and normalized distance.

The runtime report consumes `scenario_catalog.csv`, `checkpoints.csv`, `thermal_packets.csv`, and `weather_packets.csv`. It filters packets by arrival/availability step and does not use event time to admit packets. `sensor_sources.csv` is descriptive metadata. `calibration_truth.csv` is used for CAL01 metrics only; no blind labels are present in the supplied dataset. The CSV export is an offline prediction artifact, not an event submission confirmation.

The checked-in `validation_metrics.json` comes from a random 80/20 row split (AUROC 0.8108, recall 0.0755 at 0.5), which can leak scenarios across partitions. `python3 scripts/validate_transitions.py` re-evaluates the same five-feature logistic family with scenarios held out (GroupKFold by `scenario_id`): AUROC 0.832, Brier 0.116; at threshold 0.5 precision 0.65, recall 0.36; at the F1-optimal 0.31 precision 0.52, recall 0.61 (`assets/models/transition_grouped_cv.json`).

The runtime `ai-engine` currently builds an eight-feature matrix and embeds a separate eight-feature weight set. The PS1 preprocessing script trains a five-feature model and writes separate artifacts. **The PS1-trained five-feature artifact is not currently wired into that runtime inference path.** Keep those model descriptions and scores separate until an explicitly matched model/schema is integrated.

## Build and run

### GitHub Codespaces

For a Codespace without Rust, install it in the terminal with:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustup component add rustfmt clippy
```

The repository also includes `.devcontainer/devcontainer.json` with Rust and Node.js for newly created or rebuilt Codespaces. Then run:

```bash
rustc --version
cargo --version
cargo fmt --all -- --check
cargo test --workspace
cargo build --release
```

The API server embeds `ui/dist`, which is included in this archive. From the repository root:

```powershell
cargo test --workspace
cargo build --release
./target/release/api-server.exe
```

Open `http://127.0.0.1:8080`. The core demo is designed to run offline. Optional ONNX Runtime requires the matching `onnxruntime.dll`; otherwise the engine uses its pure-Rust fallback. The fallback is not the PS1-trained model unless a matching integration is added and verified.

## Architecture

| Crate | Role |
| --- | --- |
| `core-types` | Shared grid, domain types, constants, and API DTOs |
| `ai-engine` | Eight-feature runtime propensity path and acoustic demo trigger |
| `sim-engine` | Cellular simulation, resource actions, fog and routing prototypes. Units U1-U6 use `resources.csv` speed, start cell, capacity (cells) and cooldown (ceil of minutes/10 ticks) |
| `data-store` | Terrain/scenario loading and SQLite persistence |
| `api-server` | REST/WebSocket service and embedded UI |

See [DISCLOSURES.md](DISCLOSURES.md) for assumptions, data/model limitations, dependencies, and safety boundaries. The `plan/` directory is design history: proposed, stretch, or unconfirmed items there should not be read as implemented functionality unless they are also present in the runtime and verified.

## Known limitations

- Blackout checkpoint forecasts drive dispatch replay. Forecasts remain fixed for up to six simulation steps and must be refreshed by selecting another checkpoint.
- The PS1 five-feature ignition model remains separate from the eight-feature runtime spread propensity. Its metrics do not validate runtime inference.
- The simulation and dispatch policies are synthetic benchmarks without field calibration. See the compliance document for details.
- `plan/` is design history.
