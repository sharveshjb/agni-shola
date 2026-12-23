# PS 01 Blackout verification

## Inputs and provenance

The six Blackout CSV files are read by `crates/api-server/src/blackout.rs`. The four files in `core_reference/` feed `scripts/preprocess_ps1_datasets.mjs`. Terrain also feeds `scripts/blackout_features.py` when training the Blackout model. The simulator embeds the supplied `resources.csv` and reads its start cells, speeds, capacities and cooldowns. Unit roles are prototype assignments because the resource file does not specify roles.

`scripts/verify_blackout.py` checks the ten file schemas, hashes, scenario IDs, source IDs, checkpoint horizons and exported forecast coverage. `assets/exports/blackout/verification.json` records the results. The original ZIP was unavailable in this workspace. To compare the files against it, run the verifier with `--zip PATH_TO_ARCHIVE`. The report records whether that comparison ran.

## Observation rules

Thermal packets are ordered by arrival before deduplication within each scenario. Invalid timestamps and unknown source IDs are rejected. Values with `pct` units or values above 1.5 without that label are divided by 100. Values outside the accepted range are dropped. Quality hints default to 0.75 and are clamped to 0.05–1.0. A packet must have both measurement and arrival times at or before the checkpoint. The event time determines age, and the arrival time determines availability.

For each cell the fast and slow weights are `quality_hint * exp(-age / decay)`, with decay values 2 and 6 steps. Weighted sums are divided by the sum of weights plus the model prior weight. Historical means and disagreement use quality weights without decay. A weighted standard deviation above 0.25 marks a conflict. Spatial pooling and directional pooling supply additional model features. `sensor_sources.csv` supplies source identities and descriptions, with no numeric reliability weights. Source identity alone does not determine a weight.

Weather stations have no matching reliability field in `sensor_sources.csv`. The runtime takes fieldwise medians for speed, humidity and temperature from available packets measured within three steps. It expands to 12 steps when the first window has no valid speed or humidity. Wind direction uses a circular mean. Missing fields use defaults of 5 m/s, 90 degrees, 50% and 25 °C. Station positions are currently unused. The conflicting packet unit test checks quality weighting and rejects a late packet.

## Forecasts

The three CSV exports in `assets/exports/blackout/` contain 4,096 cells at each of steps 18, 30, 42, 54 and 66. The fields `p_active_burning`, `p_cumulative_affected`, `p_new_30m` and `p_new_60m` correspond to the four requested targets. The exporter checks finite probabilities, active no greater than affected, increasing new spread with horizon, and new spread no greater than the probability of being unaffected now.

The model heads are followed by a consistency projection. An observation is marked `confirmed_from_observations` when total historical quality weight is at least 0.8, its weighted mean is at least 0.95 and its weighted standard deviation is at most 0.1. These cells receive cumulative affected probability 1 and new spread probability 0. This is a sensor rule, not verified ground truth. It can misclassify cells. The original cross-validation metrics predate this projection and remain metrics for the raw heads. CAL01 scores are in sample in the API. Blind labels are unavailable.

## Dispatch replay

Choose a scenario and checkpoint in the UI. Loading resets the simulation and samples each cell's affected and active state from its forecast probabilities. Both policies start from the same samples and resource positions. The planner ranks forecast targets using active and new spread probabilities, uncertainty and estimated travel time. Hand crews can select a forecast containment line. A* uses forecast risk in its route costs. Suppression decisions use forecast active probability. The simulator applies those actions to its hidden state after the decisions. A forecast expires after six steps.

The head attack policy prioritizes active probability on the downwind side of the forecast centroid and uses the same travel, capacity, return and cooldown rules. It does not construct firelines. Both policies use the same cell and rollout random draws for a scenario and tick. Resource capacity is counted in treated or cut cells. A depleted unit returns to its starting cell before its specified cooldown. Speed is limited by distance, including diagonal movement.

`dispatch_comparison.json` records actual routes from two checkpoint resets. `head_attack_benchmark.json` records six steps for each blind scenario. Signed deltas are head attack minus planner. Containment delta remains null until both policies have contained. An uncontrolled comparison is also retained. The sampled starting state assumes independent cells, and the fixed checkpoint forecast cannot reflect subsequent wind changes. Use the checkpoint selector to load the next supplied forecast. The wind controls change simulation weather and subsequent spread, while the selected forecast remains fixed.

## Reproduce

From the repository root, build with `cargo build --release --locked` and run the resulting `target/release/api-server.exe`. The server listens on `127.0.0.1:8080`. Run the following commands to regenerate evidence.

```powershell
./target/release/api-server.exe --export-blackout assets/exports/blackout
python scripts/verify_blackout.py
node scripts/smoke_blackout.mjs
```

The smoke script starts its own server on port 8080, checks health and WebSocket frames, applies a wind change, steps the simulation, and writes the route comparison and benchmark. Port 8080 must be free. On Windows, the portable LLVM toolchain used for this audit requires its `bin` directory on `PATH` when building and running. The standard MSVC build requires Visual Studio C++ Build Tools and a Developer PowerShell.

The five-feature PS1 model and its grouped validation remain separate from the eight-feature runtime spread propensity. `runtime8_weights.json` metrics are accepted only when the schema and coefficients match the embedded fallback. No matching artifact is supplied here, so runtime validation is reported as unavailable. The optional ONNX model has no verified runtime metrics.

## Scientific limits

The benchmark uses synthetic forecasts and simulated fire behavior. It has no field validation. The existing Rothermel based spread conversion includes an illustrative hazard multiplier. Elliptical shape validation, a systematic ±30% sensitivity sweep, independent physics testing and blind labels remain outstanding. The head attack comparison is one paired synthetic run per blind scenario in the saved benchmark. It does not establish statistical superiority or operational safety.
