//! AGNI-SHOLA HTTP + WebSocket API server (`axum` + `tokio` + `rust-embed`).
//!
//! DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR OPERATIONAL FIREFIGHTING.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ai_engine::PropensityEngine;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use core_types::{
    DataQualityReport, FogModeConfig, ModelValidationMetrics, PropensitySource, ScenarioMeta,
    TacticalDelta, TerrainGridDto, WeatherState, WsTickFrame, CELL_SIZE_M, GRID_H, GRID_W,
    MAX_WS_CELLS, SIM_INTERVAL_MIN,
};
use data_store::{load_scenarios, LocalStore, NilgirisTerrainSource};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use sim_engine::SimEngine;
use tokio::sync::{watch, Notify};
use tower_http::cors::{Any, CorsLayer};

mod blackout;

#[derive(RustEmbed)]
#[folder = "../../ui/dist"]
struct UiAssets;

#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<SimEngine>>,
    store: Option<Arc<LocalStore>>,
    scenarios: Arc<Vec<ScenarioMeta>>,
    running: Arc<AtomicBool>,
    step_notify: Arc<Notify>,
    tx_frames: watch::Sender<Option<String>>,
    terrain_dto: Arc<TerrainGridDto>,
    data_quality: Arc<DataQualityReport>,
    validation_metrics: Arc<ModelValidationMetrics>,
    active_scenario: Arc<Mutex<String>>,
    blackout: Arc<blackout::BlackoutResult>,
    blackout_selection: Arc<Mutex<(String, u32)>>,
}

#[derive(Debug, Deserialize)]
struct BlackoutSelection {
    scenario_id: String,
    cutoff_step: u32,
    #[serde(default)]
    head: bool,
}

async fn preview_blackout(
    State(state): State<AppState>,
    Query(q): Query<BlackoutSelection>,
) -> Response {
    let (forecast, _, _) =
        match blackout::dispatch_input(&state.blackout, &q.scenario_id, q.cutoff_step) {
            Ok(v) => v,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
        };
    let guard = match state.engine.lock() {
        Ok(g) => g,
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation lock unavailable",
            )
        }
    };
    let routes: Vec<_> = guard
        .preview_dispatch(&forecast, q.head)
        .into_iter()
        .map(|r| serde_json::json!({"unit_id": r.unit_id, "target": r.target, "route": r.route}))
        .collect();
    Json(serde_json::json!({"scenario_id": q.scenario_id, "cutoff_step": q.cutoff_step, "head_attack": q.head, "routes": routes})).into_response()
}

async fn select_blackout(
    State(state): State<AppState>,
    Json(q): Json<BlackoutSelection>,
) -> Response {
    let (forecast, weather, ignition) =
        match blackout::dispatch_input(&state.blackout, &q.scenario_id, q.cutoff_step) {
            Ok(v) => v,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
        };
    state.running.store(false, Ordering::Relaxed);
    let engine = Arc::clone(&state.engine);
    let result = tokio::task::spawn_blocking(move || {
        let mut g = engine
            .lock()
            .map_err(|_| "simulation lock unavailable".to_string())?;
        g.set_replay_ignition(ignition)?;
        g.set_dispatch_forecast(forecast)?;
        g.set_weather(weather);
        Ok::<_, String>(g.step_tick())
    })
    .await;
    match result {
        Ok(Ok(frame)) => {
            if let Ok(mut selected) = state.blackout_selection.lock() {
                *selected = (q.scenario_id.clone(), q.cutoff_step);
            }
            broadcast_frame(&state.tx_frames, &frame);
            Json(serde_json::json!({"scenario_id": q.scenario_id, "cutoff_step": q.cutoff_step, "weather": weather, "frame": frame})).into_response()
        }
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    ok: bool,
    error: String,
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorBody {
            ok: false,
            error: msg.into(),
        }),
    )
        .into_response()
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    ok: bool,
    status: &'static str,
    disclaimer: &'static str,
    propensity_source: PropensitySource,
    propensity_label: &'static str,
    running: bool,
    tick: u64,
    grid_w: usize,
    grid_h: usize,
    cell_size_m: f32,
    sim_interval_min: f32,
    max_ws_cells: usize,
    active_scenario: String,
    data_quality: DataQualityReport,
    validation_metrics: ModelValidationMetrics,
}

#[derive(Debug, Serialize)]
struct TerrainResponse {
    #[serde(flatten)]
    terrain: TerrainGridDto,
    propensity: Vec<f32>,
    propensity_source: PropensitySource,
    propensity_label: &'static str,
}

#[derive(Debug, Deserialize)]
struct IgniteRequest {
    x: usize,
    y: usize,
    #[serde(default = "default_intensity")]
    intensity: f32,
}

fn default_intensity() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
struct ControlRequest {
    action: String,
}

#[derive(Debug, Serialize)]
struct ActionResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    running: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tick: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    merged_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    propensity_source: Option<PropensitySource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    propensity_label: Option<&'static str>,
}

#[derive(Debug, Serialize)]
struct ScenarioResponse {
    ok: bool,
    scenario: ScenarioMeta,
    weather: WeatherState,
    fog: FogModeConfig,
    propensity: Vec<f32>,
    propensity_source: PropensitySource,
    propensity_label: &'static str,
    frame: WsTickFrame,
}

async fn serve_index() -> Response {
    serve_embedded("index.html")
}

async fn serve_static(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    if path.is_empty() {
        return serve_embedded("index.html");
    }
    serve_embedded(path)
}

fn serve_embedded(path: &str) -> Response {
    match UiAssets::get(path) {
        Some(content) => {
            let mime = match path.rsplit('.').next().unwrap_or("") {
                "html" => "text/html; charset=utf-8",
                "js" => "application/javascript; charset=utf-8",
                "css" => "text/css; charset=utf-8",
                "json" => "application/json; charset=utf-8",
                "svg" => "image/svg+xml",
                "png" => "image/png",
                _ => "application/octet-stream",
            };
            ([(header::CONTENT_TYPE, mime)], content.data.into_owned()).into_response()
        }
        None => {
            if let Some(index) = UiAssets::get("index.html") {
                if !path.starts_with("api/") && !path.starts_with("ws/") {
                    return (
                        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                        index.data.into_owned(),
                    )
                        .into_response();
                }
            }
            json_err(StatusCode::NOT_FOUND, format!("asset not found: {path}"))
        }
    }
}

async fn serve_map_asset(axum::extract::Path(file): axum::extract::Path<String>) -> Response {
    if file.is_empty() || file.contains("..") || file.contains('/') || file.contains('\\') {
        return json_err(StatusCode::BAD_REQUEST, "invalid map asset name");
    }
    let path = std::path::Path::new("assets/datasets").join(&file);
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mime = if file.ends_with(".jpg") || file.ends_with(".jpeg") {
                "image/jpeg"
            } else if file.ends_with(".png") {
                "image/png"
            } else if file.ends_with(".json") {
                "application/json"
            } else {
                "application/octet-stream"
            };
            (StatusCode::OK, [(header::CONTENT_TYPE, mime)], bytes).into_response()
        }
        Err(_) => json_err(StatusCode::NOT_FOUND, "map asset not found"),
    }
}

async fn serve_dataset_json(file: &str) -> Response {
    let path = std::path::Path::new("assets/datasets").join(file);
    match tokio::fs::read(&path).await {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
            bytes,
        )
            .into_response(),
        Err(_) => json_err(StatusCode::NOT_FOUND, format!("dataset not found: {file}")),
    }
}

async fn get_live_weather() -> Response {
    serve_dataset_json("live_weather.json").await
}

async fn get_fires_history() -> Response {
    serve_dataset_json("historical_fires.json").await
}

async fn get_blackout_report(State(state): State<AppState>) -> Response {
    let mut report = (*state.blackout).clone();
    // Per-cell probabilities are served by /api/blackout/predictions.csv; keep the report small.
    for sc in &mut report.scenarios {
        for cp in &mut sc.checkpoints {
            cp.predictions.clear();
        }
    }
    Json(report).into_response()
}

async fn get_blackout_predictions(State(state): State<AppState>) -> Response {
    let report = &state.blackout;
    let mut csv = String::from("scenario_id,cutoff_step,cutoff_minute,cell_id,active_probability,cumulative_affected_probability,cumulative_affected_30m_probability,cumulative_affected_60m_probability,new_spread_30m_probability,new_spread_60m_probability\n");
    for scenario in report.scenarios.iter().filter(|s| s.split == "blind") {
        for checkpoint in &scenario.checkpoints {
            for p in &checkpoint.predictions {
                csv.push_str(&format!(
                    "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                    scenario.scenario_id,
                    checkpoint.cutoff_step,
                    checkpoint.cutoff_minute,
                    p.cell_id,
                    p.active_probability,
                    p.cumulative_affected_probability,
                    p.cumulative_affected_30m_probability,
                    p.cumulative_affected_60m_probability,
                    p.new_spread_30m_probability,
                    p.new_spread_60m_probability
                ));
            }
        }
    }
    (
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=blackout_blind_predictions.csv",
            ),
        ],
        csv,
    )
        .into_response()
}

async fn get_health(State(state): State<AppState>) -> Response {
    let (source, tick) = match state.engine.lock() {
        Ok(guard) => (
            guard.propensity_source(),
            guard.last_frame().map(|f| f.tick).unwrap_or(0),
        ),
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };
    let active_scenario = state
        .active_scenario
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| "baseline".to_string());

    Json(HealthResponse {
        ok: true,
        status: "ok",
        disclaimer: "DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR OPERATIONAL FIREFIGHTING",
        propensity_source: source,
        propensity_label: source.display_label(),
        running: state.running.load(Ordering::Relaxed),
        tick,
        grid_w: GRID_W,
        grid_h: GRID_H,
        cell_size_m: CELL_SIZE_M,
        sim_interval_min: SIM_INTERVAL_MIN,
        max_ws_cells: MAX_WS_CELLS,
        active_scenario,
        data_quality: (*state.data_quality).clone(),
        validation_metrics: (*state.validation_metrics).clone(),
    })
    .into_response()
}

async fn get_terrain(State(state): State<AppState>) -> Response {
    let (propensity, source) = match state.engine.lock() {
        Ok(guard) => (
            guard.propensity_scores().to_vec(),
            guard.propensity_source(),
        ),
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };

    Json(TerrainResponse {
        terrain: (*state.terrain_dto).clone(),
        propensity,
        propensity_source: source,
        propensity_label: source.display_label(),
    })
    .into_response()
}

async fn get_scenarios(State(state): State<AppState>) -> Response {
    Json((*state.scenarios).clone()).into_response()
}

async fn post_scenario(State(state): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    let Some(scenario) = state.scenarios.iter().find(|s| s.id == id).cloned() else {
        return json_err(StatusCode::NOT_FOUND, format!("unknown scenario id: {id}"));
    };

    let engine = Arc::clone(&state.engine);
    let scen_clone = scenario.clone();
    let selected = state
        .blackout_selection
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| ("CAL01".into(), 18));
    let blackout_report = Arc::clone(&state.blackout);
    let result = tokio::task::spawn_blocking(move || {
        let mut guard = engine
            .lock()
            .map_err(|_| "simulation state lock unavailable".to_string())?;
        guard.load_scenario(&scen_clone);
        let (forecast, _, ignition) =
            blackout::dispatch_input(&blackout_report, &selected.0, selected.1)?;
        guard.set_replay_ignition(ignition)?;
        guard.set_dispatch_forecast(forecast)?;
        let frame = guard.step_tick();
        let propensity = guard.propensity_scores().to_vec();
        let source = guard.propensity_source();
        Ok::<_, String>((frame, propensity, source))
    })
    .await;

    match result {
        Ok(Ok((frame, propensity, source))) => {
            if let Ok(mut s) = state.active_scenario.lock() {
                *s = scenario.id.clone();
            }
            broadcast_frame(&state.tx_frames, &frame);
            let weather = WeatherState {
                wind_speed_kmh: scenario.wind_speed_kmh,
                wind_dir_deg: scenario.wind_dir_deg,
                ambient_temp_c: scenario.ambient_temp_c,
                rel_humidity: scenario.rel_humidity,
            }
            .sanitized();
            let fog = scenario.fog.sanitized();

            Json(ScenarioResponse {
                ok: true,
                scenario,
                weather,
                fog,
                propensity,
                propensity_source: source,
                propensity_label: source.display_label(),
                frame,
            })
            .into_response()
        }
        Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("scenario worker failed: {e}"),
        ),
    }
}

async fn post_ignite(State(state): State<AppState>, Json(req): Json<IgniteRequest>) -> Response {
    if req.x >= GRID_W || req.y >= GRID_H {
        return json_err(
            StatusCode::BAD_REQUEST,
            format!("coordinates out of bounds: ({}, {})", req.x, req.y),
        );
    }
    let intensity = if req.intensity.is_finite() {
        req.intensity.clamp(0.1, 2.0)
    } else {
        1.0
    };

    let tick = match state.engine.lock() {
        Ok(mut guard) => {
            guard.ignite(req.x, req.y, intensity);
            guard.last_frame().map(|f| f.tick)
        }
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };
    state.step_notify.notify_one();

    Json(ActionResponse {
        ok: true,
        running: Some(state.running.load(Ordering::Relaxed)),
        tick,
        merged_count: None,
        propensity_source: None,
        propensity_label: None,
    })
    .into_response()
}

async fn post_env(State(state): State<AppState>, Json(weather): Json<WeatherState>) -> Response {
    let clean = weather.sanitized();
    let (source, tick) = match state.engine.lock() {
        Ok(mut guard) => {
            guard.set_weather(clean);
            (
                guard.propensity_source(),
                guard.last_frame().map(|f| f.tick),
            )
        }
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };
    state.step_notify.notify_one();

    Json(ActionResponse {
        ok: true,
        running: Some(state.running.load(Ordering::Relaxed)),
        tick,
        merged_count: None,
        propensity_source: Some(source),
        propensity_label: Some(source.display_label()),
    })
    .into_response()
}

async fn get_env(State(state): State<AppState>) -> Response {
    match state.engine.lock() {
        Ok(g) => Json(g.weather()).into_response(),
        Err(_) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "simulation lock unavailable",
        ),
    }
}

async fn post_fog(State(state): State<AppState>, Json(fog): Json<FogModeConfig>) -> Response {
    let clean = fog.sanitized();
    let tick = match state.engine.lock() {
        Ok(mut guard) => {
            guard.set_fog(clean);
            guard.last_frame().map(|f| f.tick)
        }
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };
    state.step_notify.notify_one();

    Json(ActionResponse {
        ok: true,
        running: Some(state.running.load(Ordering::Relaxed)),
        tick,
        merged_count: None,
        propensity_source: None,
        propensity_label: None,
    })
    .into_response()
}

async fn post_control(State(state): State<AppState>, Json(req): Json<ControlRequest>) -> Response {
    match req.action.to_ascii_lowercase().as_str() {
        "play" | "resume" | "start" => {
            state.running.store(true, Ordering::Relaxed);
            state.step_notify.notify_one();
            Json(ActionResponse {
                ok: true,
                running: Some(true),
                tick: None,
                merged_count: None,
                propensity_source: None,
                propensity_label: None,
            })
            .into_response()
        }
        "pause" | "stop" => {
            state.running.store(false, Ordering::Relaxed);
            Json(ActionResponse {
                ok: true,
                running: Some(false),
                tick: None,
                merged_count: None,
                propensity_source: None,
                propensity_label: None,
            })
            .into_response()
        }
        "step" => {
            let engine = Arc::clone(&state.engine);
            let res = tokio::task::spawn_blocking(move || {
                let mut guard = engine
                    .lock()
                    .map_err(|_| "simulation state lock unavailable".to_string())?;
                Ok::<_, String>(guard.step_tick())
            })
            .await;
            match res {
                Ok(Ok(frame)) => {
                    broadcast_frame(&state.tx_frames, &frame);
                    Json(ActionResponse {
                        ok: true,
                        running: Some(state.running.load(Ordering::Relaxed)),
                        tick: Some(frame.tick),
                        merged_count: None,
                        propensity_source: Some(frame.propensity_source),
                        propensity_label: Some(frame.propensity_source.display_label()),
                    })
                    .into_response()
                }
                Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
                Err(e) => json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("step worker failed: {e}"),
                ),
            }
        }
        "reset" => {
            let engine = Arc::clone(&state.engine);
            let scenarios = Arc::clone(&state.scenarios);
            let report = Arc::clone(&state.blackout);
            let selection = state
                .blackout_selection
                .lock()
                .map(|s| s.clone())
                .unwrap_or_else(|_| ("CAL01".into(), 18));
            let active_id = state
                .active_scenario
                .lock()
                .map(|s| s.clone())
                .unwrap_or_else(|_| "baseline".to_string());
            let res = tokio::task::spawn_blocking(move || {
                let mut guard = engine
                    .lock()
                    .map_err(|_| "simulation state lock unavailable".to_string())?;
                if let Some(s) = scenarios.iter().find(|s| s.id == active_id) {
                    guard.load_scenario(s);
                } else {
                    guard.reset();
                }
                let (forecast, weather, ignition) =
                    blackout::dispatch_input(&report, &selection.0, selection.1)?;
                guard.set_replay_ignition(ignition)?;
                guard.set_dispatch_forecast(forecast)?;
                guard.set_weather(weather);
                Ok::<_, String>(guard.step_tick())
            })
            .await;
            match res {
                Ok(Ok(frame)) => {
                    broadcast_frame(&state.tx_frames, &frame);
                    Json(ActionResponse {
                        ok: true,
                        running: Some(state.running.load(Ordering::Relaxed)),
                        tick: Some(frame.tick),
                        merged_count: None,
                        propensity_source: Some(frame.propensity_source),
                        propensity_label: Some(frame.propensity_source.display_label()),
                    })
                    .into_response()
                }
                Ok(Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
                Err(e) => json_err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("reset worker failed: {e}"),
                ),
            }
        }
        other => json_err(
            StatusCode::BAD_REQUEST,
            format!("unsupported control action: {other}"),
        ),
    }
}

async fn post_sync_merge(
    State(state): State<AppState>,
    Json(mut deltas): Json<Vec<TacticalDelta>>,
) -> Response {
    deltas.sort_by_key(|d| (d.sim_tick, d.lamport_ts, d.node_id));
    let merged_count = deltas.len();

    if let Some(store) = &state.store {
        if let Err(err) = store.append_deltas(&deltas) {
            tracing::warn!(%err, "failed to persist TacticalDelta batch");
        }
    }

    let tick = match state.engine.lock() {
        Ok(mut guard) => {
            guard.apply_deltas(&deltas);
            guard.last_frame().map(|f| f.tick)
        }
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "simulation state lock unavailable",
            );
        }
    };
    state.step_notify.notify_one();

    Json(ActionResponse {
        ok: true,
        running: Some(state.running.load(Ordering::Relaxed)),
        tick,
        merged_count: Some(merged_count),
        propensity_source: None,
        propensity_label: None,
    })
    .into_response()
}

async fn ws_stream(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    let rx = state.tx_frames.subscribe();
    ws.on_upgrade(move |socket| handle_socket(socket, rx))
}

async fn handle_socket(mut socket: WebSocket, mut rx: watch::Receiver<Option<String>>) {
    // Send latest frame immediately upon connect if available.
    let initial = { rx.borrow().clone() };
    if let Some(initial) = initial {
        if socket.send(Message::Text(initial.into())).await.is_err() {
            return;
        }
    }

    loop {
        tokio::select! {
            changed = rx.changed() => {
                if changed.is_err() {
                    break;
                }
                let maybe_json = { rx.borrow_and_update().clone() };
                if let Some(json) = maybe_json {
                    if socket.send(Message::Text(json.into())).await.is_err() {
                        break;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
}

fn broadcast_frame(tx: &watch::Sender<Option<String>>, frame: &WsTickFrame) {
    if let Ok(json) = serde_json::to_string(frame) {
        let _ = tx.send(Some(json));
    }
}

fn spawn_sim_loop(state: AppState) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(100));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            let should_step = if state.running.load(Ordering::Relaxed) {
                tokio::select! {
                    _ = interval.tick() => true,
                    _ = state.step_notify.notified() => true,
                }
            } else {
                state.step_notify.notified().await;
                true
            };

            if !should_step {
                continue;
            }

            let engine = Arc::clone(&state.engine);
            let step_res = tokio::task::spawn_blocking(move || {
                let mut guard = engine
                    .lock()
                    .map_err(|_| "simulation state lock unavailable".to_string())?;
                Ok::<_, String>(guard.step_tick())
            })
            .await;

            match step_res {
                Ok(Ok(frame)) => {
                    if frame.tick % 20 == 0 {
                        if let Some(store) = &state.store {
                            let _ = store.record_snapshot(
                                frame.tick,
                                frame.propensity_source,
                                &frame.metrics,
                            );
                        }
                    }
                    broadcast_frame(&state.tx_frames, &frame);
                }
                Ok(Err(err)) => {
                    tracing::error!(%err, "simulation step error");
                }
                Err(err) => {
                    tracing::error!(%err, "simulation worker panicked");
                }
            }
        }
    });
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--export-blackout") {
        let output = args
            .get(2)
            .map(String::as_str)
            .unwrap_or("assets/exports/blackout");
        if let Err(err) = blackout::export(
            std::path::Path::new("assets/datasets/ps1_blackout"),
            std::path::Path::new(output),
        ) {
            eprintln!("Blackout export failed: {err}");
            std::process::exit(1);
        }
        println!("Blackout predictions exported to {output}");
        return;
    }
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let (terrain, data_quality) = match NilgirisTerrainSource::default().load_terrain_with_report()
    {
        Ok(res) => res,
        Err(err) => {
            tracing::error!(%err, "failed to load terrain");
            std::process::exit(1);
        }
    };
    let terrain_dto = Arc::new(terrain.to_dto());

    let propensity_engine =
        PropensityEngine::load_or_fallback("assets/models/toy_propensity_opset15.onnx");
    let validation_metrics = Arc::new(propensity_engine.validation_metrics());

    let scenarios = Arc::new(load_scenarios("assets/scenarios"));
    let blackout = match blackout::evaluate(std::path::Path::new("assets/datasets/ps1_blackout")) {
        Ok(report) => Arc::new(report),
        Err(err) => {
            tracing::error!(%err, "Blackout forecasts could not be loaded");
            std::process::exit(1);
        }
    };
    let mut sim_engine = SimEngine::new(terrain, propensity_engine);
    let initial_scenario = scenarios
        .iter()
        .find(|s| s.id == "baseline")
        .or_else(|| scenarios.first())
        .cloned();
    let initial_id = if let Some(s) = &initial_scenario {
        sim_engine.load_scenario(s);
        s.id.clone()
    } else {
        "baseline".to_string()
    };

    let (forecast, weather, ignition) = blackout::dispatch_input(&blackout, "CAL01", 18)
        .expect("CAL01 checkpoint 18 must be available");
    sim_engine
        .set_replay_ignition(ignition)
        .expect("valid replay ignition");
    sim_engine
        .set_dispatch_forecast(forecast)
        .expect("valid Blackout forecast");
    sim_engine.set_weather(weather);

    let initial_frame = sim_engine.step_tick();
    let source = sim_engine.propensity_source();
    tracing::info!(
        source = %source.display_label(),
        tick = initial_frame.tick,
        scenarios = scenarios.len(),
        "AGNI-SHOLA simulation engine initialized"
    );

    let store = match LocalStore::open("agni_shola.db") {
        Ok(s) => Some(Arc::new(s)),
        Err(err) => {
            tracing::warn!(%err, "could not open agni_shola.db; falling back to in-memory SQLite");
            LocalStore::open_in_memory().ok().map(Arc::new)
        }
    };

    let initial_json = serde_json::to_string(&initial_frame).ok();
    let (tx_frames, _rx) = watch::channel(initial_json);

    let state = AppState {
        engine: Arc::new(Mutex::new(sim_engine)),
        store,
        scenarios,
        running: Arc::new(AtomicBool::new(false)),
        step_notify: Arc::new(Notify::new()),
        tx_frames,
        terrain_dto,
        data_quality: Arc::new(data_quality),
        validation_metrics,
        active_scenario: Arc::new(Mutex::new(initial_id)),
        blackout,
        blackout_selection: Arc::new(Mutex::new(("CAL01".into(), 18))),
    };

    spawn_sim_loop(state.clone());

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/api/health", get(get_health))
        .route("/api/terrain", get(get_terrain))
        .route("/api/scenarios", get(get_scenarios))
        .route("/api/scenario/{id}", post(post_scenario))
        .route("/api/ignite", post(post_ignite))
        .route("/api/env", get(get_env).post(post_env))
        .route("/api/fog", post(post_fog))
        .route("/api/control", post(post_control))
        .route("/api/sync/merge", post(post_sync_merge))
        .route("/api/weather/live", get(get_live_weather))
        .route("/api/fires/history", get(get_fires_history))
        .route("/api/blackout/report", get(get_blackout_report))
        .route("/api/blackout/dispatch", post(select_blackout))
        .route("/api/blackout/dispatch-preview", get(preview_blackout))
        .route(
            "/api/blackout/predictions.csv",
            get(get_blackout_predictions),
        )
        .route("/maps/{file}", get(serve_map_asset))
        .route("/ws/stream", get(ws_stream))
        .fallback(get(serve_static))
        .layer(cors)
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], 8080));
    tracing::info!("AGNI-SHOLA listening on http://{addr}");
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) => {
            tracing::error!(%err, "failed to bind {addr}");
            std::process::exit(1);
        }
    };

    if let Err(err) = axum::serve(listener, app).await {
        tracing::error!(%err, "server error");
        std::process::exit(1);
    }
}
