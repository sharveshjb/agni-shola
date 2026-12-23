//! Parallel Monte Carlo Rothermel (1972) Surface-Fire Simulation Engine for AGNI-SHOLA.
//!
//! DISCLAIMER: Uses published Rothermel (1972) INT-115 equations with Scott & Burgan (2005)
//! standard fuel models on a 50 m simulation grid.

pub mod rothermel;

use ai_engine::{
    build_feature_matrix, synthetic_crackle_window, CrackleDetector, PropensityEngine,
};
use core_types::{
    AcousticTrigger, AgentDto, AlertDto, FogModeConfig, FuelClass, MetricsDto,
    ModelValidationMetrics, PropensitySource, RothermelMetricsDto, ScenarioMeta, TacticalAction,
    TacticalDelta, TelemetryDto, TerrainGrid, TerrainGridDto, WeatherState, WsTickFrame,
    CELL_HECTARES, CELL_SIZE_M, FIRELINE_BUDGET_MIN, GRID_H, GRID_W, MAX_WS_CELLS, NUM_CELLS,
    SIM_INTERVAL_MIN,
};
use rand_xoshiro::rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::time::Instant;

pub const DEFAULT_ROLLOUTS: usize = 128;
pub const SHOLA_MOISTURE_INIT: u16 = 1000;
pub const SHOLA_DAMPING_FACTOR: f32 = 0.15;
pub const FROST_CURE_ELEV_M: f32 = 1800.0;
pub const FROST_CURE_MODIFIER: f32 = 1.35;
pub const ALPHA_DEFLECT: f32 = 0.45;
pub const G_REF: f32 = 0.6;
pub const GRAD_EPS: f32 = 1e-4;

const STATE_UNBURNED: u8 = 0;
const STATE_BURNING: u8 = 1;
const STATE_BURNED: u8 = 2;

const NEIGHBORS_8: [(isize, isize, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

#[inline]
fn next_unit_f32(rng: &mut Xoshiro256PlusPlus) -> f32 {
    // 24 bits of mantissa precision in [0.0, 1.0)
    ((rng.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
}

#[derive(Clone)]
struct RolloutState {
    states: Vec<u8>,
    m_shola: Vec<u16>,
    active: Vec<u32>,
    next_active: Vec<u32>,
    burn_count: usize,
}

impl RolloutState {
    fn new(seed_ignitions: &[u32]) -> Self {
        let mut states = vec![STATE_UNBURNED; NUM_CELLS];
        let mut active = Vec::with_capacity(seed_ignitions.len().max(16));
        for &idx in seed_ignitions {
            let i = idx as usize;
            if i < NUM_CELLS && states[i] == STATE_UNBURNED {
                states[i] = STATE_BURNING;
                active.push(idx);
            }
        }
        Self {
            states,
            m_shola: vec![SHOLA_MOISTURE_INIT; NUM_CELLS],
            active,
            next_active: Vec::with_capacity(64),
            burn_count: seed_ignitions.len(),
        }
    }

    fn from_forecast(forecast: &DispatchForecast, seed: u64, rollout: usize) -> Self {
        let mut state = Self::new(&[]);
        for (i, cell) in forecast.cells.iter().enumerate() {
            let draw = cell_random(seed, rollout, i);
            if draw < cell.affected {
                state.burn_count += 1;
                if draw < cell.active {
                    state.states[i] = STATE_BURNING;
                    state.active.push(i as u32);
                } else {
                    state.states[i] = STATE_BURNED;
                }
            }
        }
        state
    }
}

/// Computes flat-safe bounded orographic local wind vector `(wx, wy)` in `km/h`.
pub fn compute_local_wind(
    terrain: &TerrainGrid,
    weather: &WeatherState,
    fog: &FogModeConfig,
) -> Vec<[f32; 2]> {
    let dir_rad = weather.wind_dir_deg.to_radians();
    // Meteorological direction blowing toward (x, y)
    let wx_g = weather.wind_speed_kmh * dir_rad.sin();
    let wy_g = -weather.wind_speed_kmh * dir_rad.cos();
    let beta_thermal = if fog.enabled { -5.0 } else { 4.0 };

    let mut out = vec![[wx_g, wy_g]; terrain.cells.len()];
    for y in 0..terrain.height {
        for x in 0..terrain.width {
            let i = y * terrain.width + x;
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(terrain.width - 1);
            let yu = y.saturating_sub(1);
            let yd = (y + 1).min(terrain.height - 1);
            let dx_span = ((xr - xl).max(1) as f32) * terrain.cell_size_m;
            let dy_span = ((yd - yu).max(1) as f32) * terrain.cell_size_m;

            let dz_dx = (terrain.cells[y * terrain.width + xr].elevation_m
                - terrain.cells[y * terrain.width + xl].elevation_m)
                / dx_span;
            let dz_dy = (terrain.cells[yd * terrain.width + x].elevation_m
                - terrain.cells[yu * terrain.width + x].elevation_m)
                / dy_span;
            let grad_norm = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
            if grad_norm <= GRAD_EPS || !grad_norm.is_finite() {
                continue;
            }
            let s = (grad_norm / G_REF).min(1.0);
            let nx = dz_dx / grad_norm;
            let ny = dz_dy / grad_norm;
            let dot = wx_g * nx + wy_g * ny;
            let wx = wx_g - ALPHA_DEFLECT * s * dot * nx + beta_thermal * s * nx;
            let wy = wy_g - ALPHA_DEFLECT * s * dot * ny + beta_thermal * s * ny;
            out[i] = [
                if wx.is_finite() { wx } else { wx_g },
                if wy.is_finite() { wy } else { wy_g },
            ];
        }
    }
    out
}

/// Depletes fixed-point Shola canopy moisture without integer underflow.
#[inline]
pub fn deplete_shola_moisture(current: u16, intensity_adj: f32) -> u16 {
    // k_rad = 0.025/min over SIM_INTERVAL_MIN = 10.0 min
    let delta_f = (0.025 * intensity_adj * SIM_INTERVAL_MIN * 1000.0)
        .round()
        .clamp(0.0, 1000.0);
    let delta = delta_f as u16;
    current.saturating_sub(delta)
}

/// Computes pairwise Rothermel (1972) Slope-Wind-Moisture spread probability `P_spread(u -> v)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pairwise_spread_prob(
    fuel_v: FuelClass,
    elev_u: f32,
    elev_v: f32,
    dist_factor: f32,
    rel_humidity_eff: f32,
    propensity_v: f32,
    local_wind_u: [f32; 2],
    dir_uv: [f32; 2],
    shola_moisture_v: u16,
    is_firebreak_v: bool,
) -> f32 {
    if is_firebreak_v {
        // Sub-grid permeable break reduces spread strongly (not magic wall)
        return 0.03;
    }
    let moisture_frac = WeatherState::fine_fuel_moisture_from_rh(rel_humidity_eff);
    let slope_rad = ((elev_v - elev_u) / (CELL_SIZE_M * dist_factor)).atan();
    let wind_dot_kmh = (local_wind_u[0] * dir_uv[0] + local_wind_u[1] * dir_uv[1]).max(0.0);
    let wind_mps = wind_dot_kmh / 3.6;

    let r = rothermel::evaluate_cell(fuel_v, moisture_frac, wind_mps, slope_rad);
    if r.ros_m_min <= 0.0 {
        return 0.0;
    }

    let frost_mod = if elev_v > FROST_CURE_ELEV_M && fuel_v == FuelClass::Grassland {
        FROST_CURE_MODIFIER
    } else {
        1.0
    };
    let shola_damp = if fuel_v == FuelClass::Shola && shola_moisture_v > 0 {
        SHOLA_DAMPING_FACTOR
    } else {
        1.0
    };
    let p_prop = (0.75 + 0.25 * propensity_v.clamp(0.0, 1.0)).clamp(0.75, 1.0);
    let ros_eff = r.ros_m_min * frost_mod * shola_damp * p_prop;
    rothermel::ros_to_spread_prob(ros_eff, CELL_SIZE_M, SIM_INTERVAL_MIN, dist_factor)
}

/// Contiguous minimum-cost containment line generator.
///
/// Walks connected exterior boundary cells of the `>= 0.50` burn-probability contour
/// ordered by polar angle around the fire centroid, connecting adjacent segments with
/// short 8-neighbor bridges up to `budget_min`, excluding `Shola`, `Water`, `Road`,
/// and `Settlement`.
/// Returns `(chosen_indices, spent_min, contiguous_line_m)`.
pub fn select_contiguous_fireline(
    terrain: &TerrainGrid,
    burn_prob: &[f32],
    budget_min: f32,
) -> (Vec<usize>, f32, f32) {
    let w = terrain.width;
    let h = terrain.height;
    if w == 0 || h == 0 || budget_min <= 0.0 || !budget_min.is_finite() {
        return (Vec::new(), 0.0, 0.0);
    }

    // 1. Compute centroid of the >= 0.50 burn contour (zero div-by-zero safe).
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut hot_count = 0usize;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if burn_prob.get(idx).copied().unwrap_or(0.0) >= 0.50 {
                sum_x += x as f64;
                sum_y += y as f64;
                hot_count += 1;
            }
        }
    }
    if hot_count == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let cx = sum_x / hot_count as f64;
    let cy = sum_y / hot_count as f64;

    // 2. Collect exterior boundary cuttable cells around the >= 0.50 contour.
    let mut boundary: Vec<(usize, f64, f32, f32)> = Vec::new(); // (idx, angle, score, cost)
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let cell = &terrain.cells[idx];
            if !cell.fuel_type.is_cuttable() {
                continue;
            }
            let cost = cell.fuel_type.cut_cost_min();
            if cost <= 0.0 || !cost.is_finite() {
                continue;
            }
            let bp = burn_prob.get(idx).copied().unwrap_or(0.0);
            if bp >= 0.50 {
                continue;
            }
            let mut touches_hot = false;
            for &(dx, dy, _) in &NEIGHBORS_8 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let ni = (ny as usize) * w + (nx as usize);
                    if burn_prob.get(ni).copied().unwrap_or(0.0) >= 0.50 {
                        touches_hot = true;
                        break;
                    }
                }
            }
            if !touches_hot {
                continue;
            }
            let angle = (y as f64 - cy).atan2(x as f64 - cx);
            let score = (bp.max(0.05) * cell.corridor_priority) / cost;
            boundary.push((
                idx,
                angle,
                if score.is_finite() { score } else { 0.0 },
                cost,
            ));
        }
    }
    if boundary.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }

    // 3. Order by polar angle around centroid and rotate to start at best anchor cell.
    boundary.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
    let start_pos = boundary
        .iter()
        .enumerate()
        .max_by(|a, b| a.1 .2.partial_cmp(&b.1 .2).unwrap_or(Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    boundary.rotate_left(start_pos);

    // 4. Walk connected boundary cells, inserting short 8-neighbor bridges across gaps.
    let mut chosen: Vec<usize> = Vec::new();
    let mut in_line: HashSet<usize> = HashSet::new();
    let mut spent = 0.0f32;

    for (idx, _angle, _score, cost) in boundary {
        if in_line.contains(&idx) {
            continue;
        }
        if let Some(&prev) = chosen.last() {
            let px = prev % w;
            let py = prev / w;
            let tx = idx % w;
            let ty = idx / w;
            let cheb = (px as isize - tx as isize)
                .abs()
                .max((py as isize - ty as isize).abs());
            if cheb > 1 {
                if let Some((bridge, bridge_cost)) =
                    find_short_bridge(terrain, burn_prob, prev, idx, 5)
                {
                    let extra_cost = bridge_cost + cost;
                    if spent + extra_cost <= budget_min {
                        for b in bridge {
                            if in_line.insert(b) {
                                chosen.push(b);
                            }
                        }
                        spent += bridge_cost;
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
        }
        if spent + cost <= budget_min {
            in_line.insert(idx);
            chosen.push(idx);
            spent += cost;
        } else {
            break;
        }
    }

    let contiguous_line_m = chosen.len() as f32 * CELL_SIZE_M;
    (chosen, spent, contiguous_line_m)
}

/// Short BFS 8-neighbor bridge between two cuttable cells avoiding non-cuttable & hot cells.
fn find_short_bridge(
    terrain: &TerrainGrid,
    burn_prob: &[f32],
    start: usize,
    goal: usize,
    max_steps: usize,
) -> Option<(Vec<usize>, f32)> {
    use std::collections::{HashMap, VecDeque};

    let w = terrain.width;
    let h = terrain.height;
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut came_from: HashMap<usize, usize> = HashMap::new();
    queue.push_back((start, 0));
    came_from.insert(start, usize::MAX);

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_steps {
            continue;
        }
        let cx = cur % w;
        let cy = cur / w;
        for &(dx, dy, _) in &NEIGHBORS_8 {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            if ni == goal {
                let mut bridge = Vec::new();
                let mut cost = 0.0f32;
                let mut p = cur;
                while p != start && p != usize::MAX {
                    cost += terrain.cells[p].fuel_type.cut_cost_min();
                    bridge.push(p);
                    p = *came_from.get(&p).unwrap_or(&usize::MAX);
                }
                bridge.reverse();
                return Some((bridge, cost));
            }
            if came_from.contains_key(&ni) {
                continue;
            }
            let cell = &terrain.cells[ni];
            if !cell.fuel_type.is_cuttable() {
                continue;
            }
            if burn_prob.get(ni).copied().unwrap_or(0.0) >= 0.50 {
                continue;
            }
            came_from.insert(ni, cur);
            queue.push_back((ni, depth + 1));
        }
    }
    None
}

/// MVD Greedy Wavefront Visual Fireline Heuristic (kept for compatibility).
///
/// Selects unburned **cuttable** cells (`Grassland`, `Lantana`, `Acacia`, `Eucalyptus`)
/// strictly on the exterior boundary of the `0.50` burn-probability contour:
/// `burn_prob[c] < 0.50` AND `∃ n ∈ N_8(c): burn_prob[n] >= 0.50`.
/// Ranks by `score(c) = burn_prob[c] * corridor_priority[c] / cut_cost_min[c]`
/// until cumulative `cut_cost_min <= budget_min`.
pub fn select_greedy_fireline(
    terrain: &TerrainGrid,
    burn_prob: &[f32],
    budget_min: f32,
) -> (Vec<usize>, f32) {
    let w = terrain.width;
    let h = terrain.height;
    let mut candidates: Vec<(usize, f32, f32)> = Vec::new(); // (idx, score, cost)

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let cell = &terrain.cells[idx];
            if !cell.fuel_type.is_cuttable() {
                continue;
            }
            let cost = cell.fuel_type.cut_cost_min();
            if cost <= 0.0 || !cost.is_finite() {
                continue;
            }
            let bp = burn_prob.get(idx).copied().unwrap_or(0.0);
            if bp >= 0.50 {
                continue;
            }
            let mut touches_hot = false;
            for &(dx, dy, _) in &NEIGHBORS_8 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let ni = (ny as usize) * w + (nx as usize);
                    if burn_prob.get(ni).copied().unwrap_or(0.0) >= 0.50 {
                        touches_hot = true;
                        break;
                    }
                }
            }
            if !touches_hot {
                continue;
            }
            // Use a tiny floor so frontier cells near the 0.50 contour still rank sensibly.
            let score_bp = bp.max(0.05);
            let score = (score_bp * cell.corridor_priority) / cost;
            if score.is_finite() {
                candidates.push((idx, score, cost));
            }
        }
    }

    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

    let mut chosen = Vec::new();
    let mut spent = 0.0f32;
    for (idx, _score, cost) in candidates {
        if spent + cost <= budget_min {
            spent += cost;
            chosen.push(idx);
        }
    }
    (chosen, spent)
}

#[derive(Copy, Clone, PartialEq)]
struct AStarNode {
    idx: usize,
    f_cost: f32,
}
impl Eq for AStarNode {}
impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .partial_cmp(&self.f_cost)
            .unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Positive-cost A* scout pathfinding (returns `Vec<[x, y]>` from start to goal).
pub fn astar_route(
    terrain: &TerrainGrid,
    hazard: &[f32],
    start: (usize, usize),
    goal: (usize, usize),
) -> Vec<[usize; 2]> {
    let w = terrain.width;
    let h = terrain.height;
    if start.0 >= w || start.1 >= h || goal.0 >= w || goal.1 >= h {
        return vec![[start.0.min(w - 1), start.1.min(h - 1)]];
    }
    let start_idx = start.1 * w + start.0;
    let goal_idx = goal.1 * w + goal.0;
    if start_idx == goal_idx {
        return vec![[start.0, start.1]];
    }

    let mut g_score = vec![f32::INFINITY; w * h];
    let mut came_from = vec![usize::MAX; w * h];
    let mut open = BinaryHeap::new();

    g_score[start_idx] = 0.0;
    let h0 = (((goal.0 as f32 - start.0 as f32).powi(2)
        + (goal.1 as f32 - start.1 as f32).powi(2))
    .sqrt())
        * terrain.cell_size_m;
    open.push(AStarNode {
        idx: start_idx,
        f_cost: h0,
    });

    let mut expansions = 0usize;
    let max_expansions = 12_000usize;
    let mut reached = start_idx;
    let mut best_h = h0;

    while let Some(node) = open.pop() {
        if node.idx == goal_idx {
            reached = goal_idx;
            break;
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        let cx = node.idx % w;
        let cy = node.idx / w;
        let cg = g_score[node.idx];

        for &(dx, dy, dist_mult) in &NEIGHBORS_8 {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                continue;
            }
            let nux = nx as usize;
            let nuy = ny as usize;
            let ni = nuy * w + nux;
            let step_hazard = hazard.get(ni).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            // Strictly positive step cost
            let step_cost = (dist_mult * terrain.cell_size_m) + 120.0 * step_hazard;
            let tentative_g = cg + step_cost;
            if tentative_g < g_score[ni] {
                g_score[ni] = tentative_g;
                came_from[ni] = node.idx;
                let hn = (((goal.0 as f32 - nux as f32).powi(2)
                    + (goal.1 as f32 - nuy as f32).powi(2))
                .sqrt())
                    * terrain.cell_size_m;
                if hn < best_h {
                    best_h = hn;
                    reached = ni;
                }
                open.push(AStarNode {
                    idx: ni,
                    f_cost: tentative_g + hn,
                });
            }
        }
    }

    let mut path = Vec::new();
    let mut cur = reached;
    let mut guard = 0usize;
    while cur != usize::MAX && guard < 1024 {
        path.push([cur % w, cur / w]);
        if cur == start_idx {
            break;
        }
        cur = came_from[cur];
        guard += 1;
    }
    path.reverse();
    path
}

#[derive(Clone, Debug)]
struct FireUnit {
    id: String,
    kind: String,
    x: usize,
    y: usize,
    home: (usize, usize),
    speed_cells: usize,
    capacity: f32,
    max_capacity: f32,
    cooldown_ticks: u32,
    /// Full cooldown after a deployment, in 10-minute ticks (ceil of resources.csv cooldown_min / 10).
    cooldown_total_ticks: u32,
    travel_distance_m: f32,
    cells_suppressed: u32,
    lines_cut: u32,
}

/// A timestamped observation and forecast supplied by the Blackout forecaster.
#[derive(Clone, Debug, Default)]
pub struct DispatchCell {
    pub active: f32,
    pub affected: f32,
    pub new_30m: f32,
    pub new_60m: f32,
}

#[derive(Clone, Debug)]
pub struct DispatchForecast {
    pub scenario_id: String,
    pub observation_step: u32,
    pub cells: Vec<DispatchCell>,
}

impl DispatchForecast {
    pub fn valid(&self) -> bool {
        self.cells.len() == NUM_CELLS
            && self.cells.iter().all(|c| {
                [c.active, c.affected, c.new_30m, c.new_60m]
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && c.active <= c.affected + 1e-6
                    && c.new_30m <= c.new_60m + 1e-6
            })
    }
}

struct HeadAttack {
    ensemble: Vec<RolloutState>,
    units: Vec<FireUnit>,
    containment_min: Option<f32>,
}

impl HeadAttack {
    fn new(ignitions: &[u32], count: usize) -> Self {
        Self {
            ensemble: (0..count).map(|_| RolloutState::new(ignitions)).collect(),
            units: FireUnit::default_fleet(),
            containment_min: None,
        }
    }
}

/// A counter based draw keeps the same cell and rollout paired across policies.
fn cell_random(tick_seed: u64, rollout: usize, cell: usize) -> f32 {
    let mut x = tick_seed
        ^ (rollout as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cell as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
}

fn dispatch_target(
    forecast: &DispatchForecast,
    unit: &FireUnit,
    claimed: &HashSet<usize>,
    head: bool,
    wind: f32,
) -> Option<usize> {
    let (wx, wy) = (wind.to_radians().sin(), -wind.to_radians().cos());
    let (cx, cy, weight) = if head {
        forecast
            .cells
            .iter()
            .enumerate()
            .fold((0.0, 0.0, 0.0), |(x, y, w), (i, c)| {
                (
                    x + (i % GRID_W) as f32 * c.active,
                    y + (i / GRID_W) as f32 * c.active,
                    w + c.active,
                )
            })
    } else {
        (0.0, 0.0, 0.0)
    };
    let (cx, cy) = (cx / weight.max(1e-6), cy / weight.max(1e-6));
    forecast
        .cells
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            !claimed.contains(i)
                && if head {
                    c.active >= 0.15
                } else {
                    c.active.max(c.new_30m) >= 0.15
                }
        })
        .map(|(i, c)| {
            let (x, y) = ((i % GRID_W) as f32, (i / GRID_W) as f32);
            let distance = (x - unit.x as f32).hypot(y - unit.y as f32);
            let eta = distance / unit.speed_cells.max(1) as f32;
            let uncertainty = 1.0 - (2.0 * c.active - 1.0).abs();
            let value = if head {
                // Prefer currently active cells on the downwind side of the fire.
                c.active * (1.0 + 0.02 * ((x - cx) * wx + (y - cy) * wy).max(0.0))
            } else if unit.kind == "AerialDrone" {
                0.5 * uncertainty + 0.5 * c.new_30m
            } else {
                0.45 * c.active + 0.35 * c.new_30m + 0.20 * c.new_60m + 0.05 * uncertainty
            };
            (i, value / (1.0 + eta))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
}

fn planner_target(
    forecast: &DispatchForecast,
    unit: &FireUnit,
    claimed: &HashSet<usize>,
    planned: &[(usize, f32)],
    wind: f32,
) -> Option<usize> {
    if unit.kind == "HandCrew" {
        if let Some(&(i, _)) = planned.iter().find(|(i, _)| !claimed.contains(i)) {
            return Some(i);
        }
    }
    dispatch_target(forecast, unit, claimed, false, wind)
}

#[derive(Debug)]
pub struct DispatchRoute {
    pub unit_id: String,
    pub target: Option<[usize; 2]>,
    pub route: Vec<[usize; 2]>,
}

fn move_unit(
    unit: &mut FireUnit,
    terrain: &TerrainGrid,
    risk: &[f32],
    target: (usize, usize),
) -> Vec<[usize; 2]> {
    let route = astar_route(terrain, risk, (unit.x, unit.y), target);
    let mut steps = 0;
    let budget = unit.speed_cells as f32 * CELL_SIZE_M;
    let mut distance = 0.0;
    for pair in route.windows(2) {
        let diagonal = pair[0][0] != pair[1][0] && pair[0][1] != pair[1][1];
        let length = CELL_SIZE_M
            * if diagonal {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
        if distance + length > budget + 0.01 {
            break;
        }
        distance += length;
        steps += 1;
    }
    unit.travel_distance_m += distance;
    if let Some(&[x, y]) = route.get(steps) {
        unit.x = x;
        unit.y = y;
    }
    route.into_iter().take(32).collect()
}

fn begin_unit_tick(unit: &mut FireUnit, terrain: &TerrainGrid, risk: &[f32]) -> bool {
    if unit.cooldown_ticks > 0 {
        unit.cooldown_ticks -= 1;
        if unit.cooldown_ticks == 0 {
            unit.capacity = unit.max_capacity;
        }
        false
    } else if unit.capacity < 1.0 {
        if (unit.x, unit.y) != unit.home {
            let home = unit.home;
            move_unit(unit, terrain, risk, home);
        }
        if (unit.x, unit.y) == unit.home {
            unit.cooldown_ticks = unit.cooldown_total_ticks;
        }
        false
    } else {
        true
    }
}

fn suppress_from_forecast(
    unit: &mut FireUnit,
    ensemble: &mut [RolloutState],
    forecast: &DispatchForecast,
) -> u32 {
    let (radius, limit) = match unit.kind.as_str() {
        "FireEngine" => (2, 4),
        "HandCrew" => (1, 2),
        _ => (1, 2),
    };
    let mut candidates = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let (x, y) = (unit.x as isize + dx, unit.y as isize + dy);
            if x >= 0 && y >= 0 && (x as usize) < GRID_W && (y as usize) < GRID_H {
                let i = y as usize * GRID_W + x as usize;
                if forecast.cells[i].active >= 0.15 {
                    candidates.push(i);
                }
            }
        }
    }
    candidates.sort_by(|&a, &b| {
        forecast.cells[b]
            .active
            .total_cmp(&forecast.cells[a].active)
            .then(a.cmp(&b))
    });
    candidates.truncate(limit.min(unit.capacity as usize));
    for &i in &candidates {
        for state in ensemble.iter_mut() {
            if state.states[i] == STATE_BURNING {
                state.states[i] = STATE_BURNED;
            }
            state.active.retain(|&a| a as usize != i);
        }
    }
    let count = candidates.len() as u32;
    unit.capacity -= count as f32;
    unit.cells_suppressed += count;
    count
}

impl FireUnit {
    /// Resource parameters come directly from the supplied PS1 reference.
    fn default_fleet() -> Vec<Self> {
        let csv =
            include_str!("../../../assets/datasets/ps1_blackout/core_reference/resources.csv");
        csv.lines()
            .skip(1)
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let fields: Vec<_> = line.trim().split(',').collect();
                let id = fields[0];
                let cell: usize = fields[1]
                    .strip_prefix('C')
                    .expect("resource cell prefix")
                    .parse()
                    .expect("resource cell");
                assert!(cell < NUM_CELLS, "resource cell outside grid");
                let speed: f32 = fields[2].parse().expect("resource speed");
                let capacity: f32 = fields[3].parse().expect("resource capacity");
                let cooldown: f32 = fields[4].parse().expect("resource cooldown");
                let kind = match id {
                    "U1" | "U2" | "U6" => "HandCrew",
                    "U3" | "U5" => "FireEngine",
                    "U4" => "AerialDrone",
                    _ => panic!("unknown resource role: {id}"),
                };
                let home = (cell % GRID_W, cell / GRID_W);
                Self {
                    id: id.into(),
                    kind: kind.into(),
                    x: home.0,
                    y: home.1,
                    home,
                    speed_cells: (speed * SIM_INTERVAL_MIN / CELL_SIZE_M).floor() as usize,
                    capacity,
                    max_capacity: capacity,
                    cooldown_ticks: 0,
                    cooldown_total_ticks: (cooldown / SIM_INTERVAL_MIN).ceil() as u32,
                    travel_distance_m: 0.0,
                    cells_suppressed: 0,
                    lines_cut: 0,
                }
            })
            .collect()
    }
}

/// Core simulation engine owning the terrain grid, propensity prior, parallel Monte Carlo
/// ensemble (protected + shadow uncontrolled), fog belief filter, acoustic nodes, and
/// coordinated firefighting units.
pub struct SimEngine {
    terrain: TerrainGrid,
    propensity_engine: PropensityEngine,
    propensity_scores: Vec<f32>,
    propensity_source: PropensitySource,
    last_inference_ms: f32,
    weather: WeatherState,
    fog: FogModeConfig,
    local_wind: Vec<[f32; 2]>,
    tick: u64,
    rollouts_count: usize,
    protected_ensemble: Vec<RolloutState>,
    uncontrolled_ensemble: Vec<RolloutState>,
    head_attack: HeadAttack,
    dispatch_forecast: Option<DispatchForecast>,
    initial_ignitions: Vec<u32>,
    firebreaks_mask: Vec<bool>,
    firebreaks_list: Vec<[usize; 2]>,
    fireline_budget_used_min: f32,
    retardant_used_units: f32,
    containment_time_min: Option<f32>,
    baseline_containment_time_min: Option<f32>,
    burn_prob: Vec<f32>,
    belief_p_fire: Vec<f32>,
    entropy: Vec<f32>,
    acoustic_nodes: Vec<(u16, usize, usize, f32)>, // (node_id, x, y, radius_m)
    crackle_detector: CrackleDetector,
    units: Vec<FireUnit>,
    last_frame: Option<WsTickFrame>,
    pending_deltas: Vec<TacticalDelta>,
    base_seed: u64,
}

impl SimEngine {
    pub fn new(terrain: TerrainGrid, propensity_engine: PropensityEngine) -> Self {
        let weather = WeatherState::default();
        let fog = FogModeConfig::default();
        let features = build_feature_matrix(&terrain, &weather);
        let prop = propensity_engine.infer(&features);
        let local_wind = compute_local_wind(&terrain, &weather, &fog);

        let initial_ignitions = vec![(37 * GRID_W + 23) as u32];
        let protected_ensemble = (0..DEFAULT_ROLLOUTS)
            .map(|_| RolloutState::new(&initial_ignitions))
            .collect();
        let uncontrolled_ensemble = (0..DEFAULT_ROLLOUTS)
            .map(|_| RolloutState::new(&initial_ignitions))
            .collect();
        let head_attack = HeadAttack::new(&initial_ignitions, DEFAULT_ROLLOUTS);

        // Fixed illustrative acoustic sensor nodes positioned across the 64x64 valley fog band.
        let acoustic_nodes = vec![
            (1, 22, 35, 700.0),
            (2, 32, 31, 700.0),
            (3, 41, 34, 700.0),
            (4, 18, 41, 700.0),
        ];

        Self {
            terrain,
            propensity_engine,
            propensity_scores: prop.scores,
            propensity_source: prop.source,
            last_inference_ms: prop.inference_ms,
            weather,
            fog,
            local_wind,
            tick: 0,
            rollouts_count: DEFAULT_ROLLOUTS,
            protected_ensemble,
            uncontrolled_ensemble,
            head_attack,
            dispatch_forecast: None,
            initial_ignitions,
            firebreaks_mask: vec![false; NUM_CELLS],
            firebreaks_list: Vec::new(),
            fireline_budget_used_min: 0.0,
            retardant_used_units: 0.0,
            containment_time_min: None,
            baseline_containment_time_min: None,
            burn_prob: vec![0.0; NUM_CELLS],
            belief_p_fire: vec![0.0; NUM_CELLS],
            entropy: vec![0.0; NUM_CELLS],
            acoustic_nodes,
            crackle_detector: CrackleDetector::new(),
            units: FireUnit::default_fleet(),
            last_frame: None,
            pending_deltas: Vec::new(),
            base_seed: 0xA611_5401_2026_0001,
        }
    }

    pub fn terrain_dto(&self) -> TerrainGridDto {
        self.terrain.to_dto()
    }

    pub fn propensity_scores(&self) -> &[f32] {
        &self.propensity_scores
    }

    pub fn propensity_source(&self) -> PropensitySource {
        self.propensity_source
    }

    pub fn validation_metrics(&self) -> ModelValidationMetrics {
        self.propensity_engine.validation_metrics()
    }

    pub fn weather(&self) -> WeatherState {
        self.weather
    }

    pub fn fog(&self) -> FogModeConfig {
        self.fog
    }

    pub fn last_frame(&self) -> Option<&WsTickFrame> {
        self.last_frame.as_ref()
    }

    pub fn drain_pending_deltas(&mut self) -> Vec<TacticalDelta> {
        std::mem::take(&mut self.pending_deltas)
    }

    fn recompute_propensity_and_wind(&mut self) {
        let features = build_feature_matrix(&self.terrain, &self.weather);
        let prop = self.propensity_engine.infer(&features);
        self.propensity_scores = prop.scores;
        self.propensity_source = prop.source;
        self.last_inference_ms = prop.inference_ms;
        self.local_wind = compute_local_wind(&self.terrain, &self.weather, &self.fog);
    }

    pub fn load_scenario(&mut self, scenario: &ScenarioMeta) {
        self.weather = WeatherState {
            wind_speed_kmh: scenario.wind_speed_kmh,
            wind_dir_deg: scenario.wind_dir_deg,
            ambient_temp_c: scenario.ambient_temp_c,
            rel_humidity: scenario.rel_humidity,
        }
        .sanitized();
        self.fog = scenario.fog.sanitized();
        self.initial_ignitions.clear();
        for &[x, y, _intensity] in &scenario.ignitions {
            let ux = (x.max(0.0) as usize).min(self.terrain.width.saturating_sub(1));
            let uy = (y.max(0.0) as usize).min(self.terrain.height.saturating_sub(1));
            self.initial_ignitions
                .push((uy * self.terrain.width + ux) as u32);
        }
        if self.initial_ignitions.is_empty() {
            self.initial_ignitions.push((37 * GRID_W + 23) as u32);
        }
        self.recompute_propensity_and_wind();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.tick = self
            .dispatch_forecast
            .as_ref()
            .map_or(0, |f| f.observation_step as u64);
        self.protected_ensemble = (0..self.rollouts_count)
            .map(|r| match &self.dispatch_forecast {
                Some(f) => RolloutState::from_forecast(f, self.base_seed ^ self.tick, r),
                None => RolloutState::new(&self.initial_ignitions),
            })
            .collect();
        self.uncontrolled_ensemble = self.protected_ensemble.clone();
        self.head_attack = HeadAttack {
            ensemble: self.protected_ensemble.clone(),
            units: FireUnit::default_fleet(),
            containment_min: None,
        };
        self.firebreaks_mask.fill(false);
        self.firebreaks_list.clear();
        self.fireline_budget_used_min = 0.0;
        self.retardant_used_units = 0.0;
        self.containment_time_min = None;
        self.baseline_containment_time_min = None;
        self.burn_prob.fill(0.0);
        self.belief_p_fire.fill(0.0);
        self.entropy.fill(0.0);
        if let Some(f) = &self.dispatch_forecast {
            for (i, c) in f.cells.iter().enumerate() {
                self.burn_prob[i] = c.affected;
                self.belief_p_fire[i] = c.active;
            }
        } else {
            for &idx in &self.initial_ignitions {
                if (idx as usize) < NUM_CELLS {
                    self.burn_prob[idx as usize] = 1.0;
                    self.belief_p_fire[idx as usize] = 1.0;
                }
            }
        }
        self.units = FireUnit::default_fleet();
        self.last_frame = None;
    }

    /// Install a validated forecast. Dispatch uses this input exclusively for decisions.
    pub fn set_dispatch_forecast(&mut self, forecast: DispatchForecast) -> Result<(), String> {
        if !forecast.valid() {
            return Err("invalid dispatch forecast".into());
        }
        self.base_seed = forecast
            .scenario_id
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
            });
        self.dispatch_forecast = Some(forecast);
        self.reset();
        Ok(())
    }

    pub fn set_replay_ignition(&mut self, cell: usize) -> Result<(), String> {
        if cell >= NUM_CELLS {
            return Err("invalid ignition cell".into());
        }
        self.initial_ignitions = vec![cell as u32];
        Ok(())
    }

    pub fn ignite(&mut self, x: usize, y: usize, intensity: f32) {
        if let Some(idx) = self.terrain.idx(x, y) {
            let idx_u32 = idx as u32;
            let rad = if intensity >= 0.85 { 1isize } else { 0isize };
            let mut new_cells = Vec::new();
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0
                        && ny >= 0
                        && (nx as usize) < self.terrain.width
                        && (ny as usize) < self.terrain.height
                    {
                        let ni = (ny as usize) * self.terrain.width + (nx as usize);
                        if self.terrain.cells[ni].fuel_type != FuelClass::Water {
                            new_cells.push(ni);
                        }
                    }
                }
            }
            for state in &mut self.protected_ensemble {
                for &ni in &new_cells {
                    if state.states[ni] == STATE_UNBURNED {
                        state.states[ni] = STATE_BURNING;
                        state.active.push(ni as u32);
                        state.burn_count += 1;
                    }
                }
            }
            for state in &mut self.uncontrolled_ensemble {
                for &ni in &new_cells {
                    if state.states[ni] == STATE_UNBURNED {
                        state.states[ni] = STATE_BURNING;
                        state.active.push(ni as u32);
                        state.burn_count += 1;
                    }
                }
            }
            for state in &mut self.head_attack.ensemble {
                for &ni in &new_cells {
                    if state.states[ni] == STATE_UNBURNED {
                        state.states[ni] = STATE_BURNING;
                        state.active.push(ni as u32);
                        state.burn_count += 1;
                    }
                }
            }
            self.head_attack.containment_min = None;
            self.burn_prob[idx] = 1.0;
            self.belief_p_fire[idx] = 1.0;
            self.containment_time_min = None;
            self.baseline_containment_time_min = None;
            if self.fog.comms_blackout {
                self.pending_deltas.push(TacticalDelta {
                    sim_tick: self.tick as u32,
                    lamport_ts: self.tick,
                    node_id: 0,
                    action: TacticalAction::Ignite {
                        x: x.min(u16::MAX as usize) as u16,
                        y: y.min(u16::MAX as usize) as u16,
                        intensity: intensity.clamp(0.0, 1.0),
                    },
                });
            }
            let _ = idx_u32;
        }
    }

    pub fn set_weather(&mut self, weather: WeatherState) {
        self.weather = weather.sanitized();
        self.recompute_propensity_and_wind();
    }

    pub fn set_fog(&mut self, fog: FogModeConfig) {
        self.fog = fog.sanitized();
        self.local_wind = compute_local_wind(&self.terrain, &self.weather, &self.fog);
    }

    pub fn apply_deltas(&mut self, deltas: &[TacticalDelta]) {
        let mut sorted = deltas.to_vec();
        sorted.sort_by_key(|d| (d.sim_tick, d.lamport_ts, d.node_id));
        for d in sorted {
            match d.action {
                TacticalAction::Ignite { x, y, intensity } => {
                    self.ignite(x as usize, y as usize, intensity);
                }
                TacticalAction::CutFireline { x, y } => {
                    if let Some(idx) = self.terrain.idx(x as usize, y as usize) {
                        let cell = &self.terrain.cells[idx];
                        if cell.fuel_type.is_cuttable() && !self.firebreaks_mask[idx] {
                            self.firebreaks_mask[idx] = true;
                            self.firebreaks_list.push([x as usize, y as usize]);
                            self.fireline_budget_used_min += cell.fuel_type.cut_cost_min();
                        }
                    }
                }
                TacticalAction::SetFog { enabled } => {
                    let mut next = self.fog;
                    next.enabled = enabled;
                    self.set_fog(next);
                }
                TacticalAction::WeatherUpdate {
                    wind_speed_kmh,
                    wind_dir_deg,
                    rel_humidity,
                } => {
                    let mut w = self.weather;
                    w.wind_speed_kmh = wind_speed_kmh;
                    w.wind_dir_deg = wind_dir_deg;
                    w.rel_humidity = rel_humidity;
                    self.set_weather(w);
                }
            }
        }
    }

    fn advance_ensemble_parallel(
        ensemble: &mut [RolloutState],
        terrain: &TerrainGrid,
        propensity: &[f32],
        local_wind: &[[f32; 2]],
        weather: &WeatherState,
        fog: &FogModeConfig,
        firebreaks: Option<&[bool]>,
        tick_seed: u64,
    ) {
        let w = terrain.width;
        let h = terrain.height;
        ensemble
            .par_iter_mut()
            .enumerate()
            .for_each(|(rollout_idx, st)| {
                if st.active.is_empty() {
                    return;
                }
                // Collect unique unburned neighbor candidates and accumulate ∏(1 - P_spread).
                let mut no_ignite: Vec<(u32, f32)> = Vec::with_capacity(st.active.len() * 4);
                let mut pos_map = std::collections::HashMap::<u32, usize>::new();

                for &u_u32 in &st.active {
                    let u = u_u32 as usize;
                    let ux = u % w;
                    let uy = u / w;
                    let elev_u = terrain.cells[u].elevation_m;
                    let wind_u = local_wind[u];

                    for &(dx, dy, dist_f) in &NEIGHBORS_8 {
                        let nx = ux as isize + dx;
                        let ny = uy as isize + dy;
                        if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                            continue;
                        }
                        let v = (ny as usize) * w + (nx as usize);
                        if st.states[v] != STATE_UNBURNED {
                            continue;
                        }
                        let cell_v = &terrain.cells[v];
                        if cell_v.fuel_type == FuelClass::Shola && st.m_shola[v] > 0 {
                            st.m_shola[v] = deplete_shola_moisture(st.m_shola[v], 0.8);
                        }
                        let rh_eff =
                            fog.effective_humidity(weather.rel_humidity, cell_v.elevation_m);
                        let dir_uv = [dx as f32 / dist_f, dy as f32 / dist_f];
                        let is_break = firebreaks.map(|fb| fb[v]).unwrap_or(false);
                        let p = pairwise_spread_prob(
                            cell_v.fuel_type,
                            elev_u,
                            cell_v.elevation_m,
                            dist_f,
                            rh_eff,
                            propensity[v],
                            wind_u,
                            dir_uv,
                            st.m_shola[v],
                            is_break,
                        );
                        if p <= 0.0 {
                            continue;
                        }
                        let v_u32 = v as u32;
                        if let Some(&slot) = pos_map.get(&v_u32) {
                            no_ignite[slot].1 *= 1.0 - p;
                        } else {
                            let slot = no_ignite.len();
                            pos_map.insert(v_u32, slot);
                            no_ignite.push((v_u32, 1.0 - p));
                        }
                    }

                    // Burning cells burn for 1 tick then transition to Burned.
                    st.states[u] = STATE_BURNED;
                }

                st.next_active.clear();
                for (v_u32, prod_no_ignite) in no_ignite {
                    let p_total = (1.0 - prod_no_ignite).clamp(0.0, 1.0);
                    if cell_random(tick_seed, rollout_idx, v_u32 as usize) < p_total {
                        let v = v_u32 as usize;
                        st.states[v] = STATE_BURNING;
                        st.next_active.push(v_u32);
                        st.burn_count += 1;
                    }
                }
                std::mem::swap(&mut st.active, &mut st.next_active);
            });
    }

    fn planning_inputs(
        &self,
        forecast: Option<&DispatchForecast>,
    ) -> (Vec<f32>, Vec<(usize, f32)>) {
        let risk: Vec<f32> = forecast
            .map(|f| f.cells.iter().map(|c| c.affected.max(c.new_30m)).collect())
            .unwrap_or_else(|| vec![0.0; NUM_CELLS]);
        let budget = (FIRELINE_BUDGET_MIN - self.fireline_budget_used_min).max(0.0);
        let (line, _, _) = select_contiguous_fireline(&self.terrain, &risk, budget);
        let mut ranked: Vec<_> = line
            .into_iter()
            .filter(|&i| !self.firebreaks_mask[i])
            .map(|i| {
                let c = &self.terrain.cells[i];
                (
                    i,
                    risk[i].max(0.05) * c.corridor_priority / c.fuel_type.cut_cost_min().max(1.0),
                )
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        (risk, ranked)
    }

    /// Preview the same target selection and path calculation used during a dispatch tick.
    pub fn preview_dispatch(&self, forecast: &DispatchForecast, head: bool) -> Vec<DispatchRoute> {
        let (risk, planned) = self.planning_inputs(Some(forecast));
        let mut claimed = HashSet::new();
        let units = if head {
            &self.head_attack.units
        } else {
            &self.units
        };
        units
            .iter()
            .map(|unit| {
                let target = if unit.cooldown_ticks > 0 || unit.capacity < 1.0 {
                    None
                } else if head {
                    dispatch_target(forecast, unit, &claimed, true, self.weather.wind_dir_deg)
                } else {
                    planner_target(
                        forecast,
                        unit,
                        &claimed,
                        &planned,
                        self.weather.wind_dir_deg,
                    )
                };
                let mut copy = unit.clone();
                let route = if let Some(i) = target {
                    claimed.insert(i);
                    move_unit(&mut copy, &self.terrain, &risk, (i % GRID_W, i / GRID_W))
                } else if unit.cooldown_ticks == 0 && unit.capacity >= 1.0 {
                    let home = copy.home;
                    move_unit(&mut copy, &self.terrain, &risk, home)
                } else {
                    Vec::new()
                };
                DispatchRoute {
                    unit_id: unit.id.clone(),
                    target: target.map(|i| [i % GRID_W, i / GRID_W]),
                    route,
                }
            })
            .collect()
    }

    /// Advances the protected, head attack and uncontrolled ensembles by one tick.
    pub fn step_tick(&mut self) -> WsTickFrame {
        let start = Instant::now();
        self.tick += 1;
        let tick_seed = self.base_seed ^ self.tick.wrapping_mul(0xD1B5_4A32_D192_ED03);

        Self::advance_ensemble_parallel(
            &mut self.protected_ensemble,
            &self.terrain,
            &self.propensity_scores,
            &self.local_wind,
            &self.weather,
            &self.fog,
            Some(&self.firebreaks_mask),
            tick_seed,
        );
        Self::advance_ensemble_parallel(
            &mut self.uncontrolled_ensemble,
            &self.terrain,
            &self.propensity_scores,
            &self.local_wind,
            &self.weather,
            &self.fog,
            None,
            tick_seed, // Identical PRNG seed for fair baseline vs optimised comparison
        );
        Self::advance_ensemble_parallel(
            &mut self.head_attack.ensemble,
            &self.terrain,
            &self.propensity_scores,
            &self.local_wind,
            &self.weather,
            &self.fog,
            None,
            tick_seed,
        );

        let step_elapsed = start.elapsed().as_secs_f32().max(1e-5);
        let mc_rollouts_per_sec = (self.rollouts_count as f32 * 2.0) / step_elapsed;

        // Aggregate burn probability across protected rollouts.
        let mut counts = vec![0u16; NUM_CELLS];
        let mut active_counts = vec![0u16; NUM_CELLS];
        let mut total_burned_prot = 0usize;
        for st in &self.protected_ensemble {
            total_burned_prot += st.burn_count;
            for (i, &s) in st.states.iter().enumerate() {
                if s != STATE_UNBURNED {
                    counts[i] += 1;
                    if s == STATE_BURNING {
                        active_counts[i] += 1;
                    }
                }
            }
        }
        let inv_n = 1.0 / (self.rollouts_count as f32);
        for i in 0..NUM_CELLS {
            self.burn_prob[i] = (counts[i] as f32 * inv_n).clamp(0.0, 1.0);
        }

        let total_burned_unctrl: usize = self
            .uncontrolled_ensemble
            .iter()
            .map(|s| s.burn_count)
            .sum();
        let baseline_active_total: usize = self
            .uncontrolled_ensemble
            .iter()
            .map(|s| s.active.len())
            .sum();
        let prot_active_total: usize = self.protected_ensemble.iter().map(|s| s.active.len()).sum();

        if prot_active_total == 0 && self.containment_time_min.is_none() {
            self.containment_time_min = Some(self.tick as f32 * SIM_INTERVAL_MIN);
        }
        if baseline_active_total == 0 && self.baseline_containment_time_min.is_none() {
            self.baseline_containment_time_min = Some(self.tick as f32 * SIM_INTERVAL_MIN);
        }

        let ha_prot = (total_burned_prot as f32 * inv_n) * CELL_HECTARES;
        let ha_unctrl = (total_burned_unctrl as f32 * inv_n) * CELL_HECTARES;
        let ha_saved = ha_unctrl - ha_prot;
        let containment_pct = if ha_unctrl > 0.01 {
            (ha_saved / ha_unctrl) * 100.0
        } else {
            0.0
        };
        let spread_reduction_pct = containment_pct;

        // Compute optimal recommended containment frontier (persistent firebreaks are cut by units, never teleported).
        let current_forecast = self
            .dispatch_forecast
            .as_ref()
            .filter(|f| self.tick <= f.observation_step as u64 + 6);
        let (planning_risk, planned_ranked) = self.planning_inputs(current_forecast);

        // Collect active fires (probabilistic majority or >= 20% of rollouts)
        let mut active_fires = Vec::new();
        for (i, &ac) in active_counts.iter().enumerate() {
            if (ac as f32 * inv_n) >= 0.20 {
                active_fires.push([i % GRID_W, i / GRID_W]);
            }
        }

        // Non-directional acoustic triggers via real rustfft crackle scoring
        let mut acoustic_triggers = Vec::new();
        if self.fog.enabled && self.fog.acoustic_enabled {
            let crackle_win = synthetic_crackle_window(true);
            let quiet_win = synthetic_crackle_window(false);
            let (active_ratio, _) = self.crackle_detector.window_ratio(&crackle_win);
            let (quiet_ratio, _) = self.crackle_detector.window_ratio(&quiet_win);
            for &(node_id, nx, ny, radius_m) in &self.acoustic_nodes {
                let rad_cells = (radius_m / CELL_SIZE_M) as f32;
                let near_fire = active_fires.iter().any(|&[fx, fy]| {
                    let dx = fx as f32 - nx as f32;
                    let dy = fy as f32 - ny as f32;
                    (dx * dx + dy * dy).sqrt() <= rad_cells * 1.4
                });
                let ratio = if near_fire { active_ratio } else { quiet_ratio };
                let (trig, _) = self.crackle_detector.evaluate_m_of_n(&[
                    ratio,
                    ratio,
                    ratio,
                    quiet_ratio,
                    ratio,
                ]);
                if trig {
                    acoustic_triggers.push(AcousticTrigger {
                        node_id,
                        x: nx,
                        y: ny,
                        radius_m,
                        crackle_ratio: ratio,
                    });
                }
            }
        }

        // Heuristic Occupancy Belief Filter & Binary Shannon Entropy
        let mut vis_rng = Xoshiro256PlusPlus::seed_from_u64(tick_seed ^ 0xBEEF_CAFE);
        let mut max_entropy_cell: Option<(usize, f32)> = None;
        for i in 0..NUM_CELLS {
            let elev = self.terrain.cells[i].elevation_m;
            let in_fog = self.fog.in_fog_band(elev);
            let occluded = in_fog && next_unit_f32(&mut vis_rng) < self.fog.visibility_dropout;

            if occluded {
                // Uncertainty grows slightly inside occluded fog band
                let p = 0.88 * self.belief_p_fire[i] + 0.12 * self.burn_prob[i].max(0.18);
                self.belief_p_fire[i] = p.clamp(0.01, 0.99);
            } else {
                // Clear observation anchors belief to true simulated probability
                self.belief_p_fire[i] =
                    (0.35 * self.belief_p_fire[i] + 0.65 * self.burn_prob[i]).clamp(0.0, 1.0);
            }

            let p = self.belief_p_fire[i];
            let h_bin = if p <= 0.001 || p >= 0.999 {
                0.0
            } else {
                -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
            };
            self.entropy[i] = if h_bin.is_finite() {
                h_bin.clamp(0.0, 1.0)
            } else {
                0.0
            };

            if in_fog && self.entropy[i] > 0.25 {
                let voi = self.entropy[i] * (1.0 + 0.6 * self.terrain.cells[i].corridor_priority);
                if max_entropy_cell.map(|(_, best)| voi > best).unwrap_or(true) {
                    max_entropy_cell = Some((i, voi));
                }
            }
        }

        // Boost belief priors inside circular non-directional acoustic trigger rings
        for trig in &acoustic_triggers {
            let rad_c = (trig.radius_m / CELL_SIZE_M).ceil() as isize;
            for dy in -rad_c..=rad_c {
                for dx in -rad_c..=rad_c {
                    if dx * dx + dy * dy <= rad_c * rad_c {
                        let x = trig.x as isize + dx;
                        let y = trig.y as isize + dy;
                        if x >= 0 && y >= 0 && (x as usize) < GRID_W && (y as usize) < GRID_H {
                            let i = (y as usize) * GRID_W + (x as usize);
                            self.belief_p_fire[i] = self.belief_p_fire[i].max(0.45).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }

        // Dispatch decisions use only the timestamped Blackout forecast.
        {
            let mut claimed = HashSet::new();
            for unit in &mut self.head_attack.units {
                if !begin_unit_tick(unit, &self.terrain, &planning_risk) {
                    continue;
                }
                let Some(forecast) = current_forecast else {
                    continue;
                };
                if let Some(i) =
                    dispatch_target(forecast, unit, &claimed, true, self.weather.wind_dir_deg)
                {
                    claimed.insert(i);
                    move_unit(
                        unit,
                        &self.terrain,
                        &planning_risk,
                        (i % GRID_W, i / GRID_W),
                    );
                } else {
                    let home = unit.home;
                    move_unit(unit, &self.terrain, &planning_risk, home);
                }
                suppress_from_forecast(unit, &mut self.head_attack.ensemble, forecast);
            }
        }
        let mut claimed_targets: HashSet<usize> = HashSet::new();
        let mut agents = Vec::with_capacity(self.units.len());
        for unit_idx in 0..self.units.len() {
            let mut unit = self.units[unit_idx].clone();
            let mut status = "Idle".to_string();
            let mut path_out = Vec::new();
            if !begin_unit_tick(&mut unit, &self.terrain, &planning_risk) {
                status = if unit.cooldown_ticks > 0 {
                    "Cooldown"
                } else {
                    "Returning"
                }
                .into();
            } else if let Some(forecast) = current_forecast {
                let target = planner_target(
                    forecast,
                    &unit,
                    &claimed_targets,
                    &planned_ranked,
                    self.weather.wind_dir_deg,
                );
                if let Some(i) = target {
                    claimed_targets.insert(i);
                    let dest = (i % GRID_W, i / GRID_W);
                    let old = (unit.x, unit.y);
                    path_out = move_unit(&mut unit, &self.terrain, &planning_risk, dest);
                    if old != (unit.x, unit.y) {
                        status = "Moving".into();
                    }
                } else {
                    let home = unit.home;
                    path_out = move_unit(&mut unit, &self.terrain, &planning_risk, home);
                }
                if unit.kind != "AerialDrone" && unit.capacity >= 1.0 {
                    let mut candidates = vec![unit.y * GRID_W + unit.x];
                    for &(dx, dy, _) in &NEIGHBORS_8 {
                        let (x, y) = (unit.x as isize + dx, unit.y as isize + dy);
                        if x >= 0 && y >= 0 && (x as usize) < GRID_W && (y as usize) < GRID_H {
                            candidates.push(y as usize * GRID_W + x as usize);
                        }
                    }
                    for i in candidates {
                        if !self.firebreaks_mask[i]
                            && self.terrain.cells[i].fuel_type.is_cuttable()
                            && planned_ranked.iter().any(|(p, _)| *p == i)
                        {
                            let cost = self.terrain.cells[i].fuel_type.cut_cost_min();
                            if self.fireline_budget_used_min + cost <= FIRELINE_BUDGET_MIN {
                                self.firebreaks_mask[i] = true;
                                self.firebreaks_list.push([i % GRID_W, i / GRID_W]);
                                self.fireline_budget_used_min += cost;
                                unit.lines_cut += 1;
                                unit.capacity -= 1.0;
                                status = "CuttingLine".into();
                                break;
                            }
                        }
                    }
                }
                let used =
                    suppress_from_forecast(&mut unit, &mut self.protected_ensemble, forecast);
                self.retardant_used_units += used as f32;
                if used > 0 {
                    status = "Suppressing".into();
                }
            }
            agents.push(AgentDto {
                id: unit.id.clone(),
                kind: unit.kind.clone(),
                x: unit.x,
                y: unit.y,
                status,
                path: path_out,
                capacity: unit.capacity,
                max_capacity: unit.max_capacity,
                cooldown_ticks: unit.cooldown_ticks,
                travel_distance_m: unit.travel_distance_m,
                cells_suppressed: unit.cells_suppressed,
                lines_cut: unit.lines_cut,
            });
            self.units[unit_idx] = unit;
        }

        if self
            .head_attack
            .ensemble
            .iter()
            .all(|s| s.active.is_empty())
            && self.head_attack.containment_min.is_none()
        {
            self.head_attack.containment_min = Some(self.tick as f32 * SIM_INTERVAL_MIN);
        }
        if self.protected_ensemble.iter().all(|s| s.active.is_empty())
            && self.containment_time_min.is_none()
        {
            self.containment_time_min = Some(self.tick as f32 * SIM_INTERVAL_MIN);
        }
        let head_burned_ha = self
            .head_attack
            .ensemble
            .iter()
            .map(|s| s.burn_count)
            .sum::<usize>() as f32
            * inv_n
            * CELL_HECTARES;
        let head_resource_units: f32 = self
            .head_attack
            .units
            .iter()
            .map(|u| (u.cells_suppressed + u.lines_cut) as f32)
            .sum();
        let planned_resource_units: f32 = self
            .units
            .iter()
            .map(|u| (u.cells_suppressed + u.lines_cut) as f32)
            .sum();

        let total_travel_distance_m: f32 = self.units.iter().map(|u| u.travel_distance_m).sum();
        let total_max_cap: f32 = self.units.iter().map(|u| u.max_capacity).sum();
        let resource_consumption_pct = if FIRELINE_BUDGET_MIN > 0.0 && total_max_cap > 0.0 {
            (((self.fireline_budget_used_min / FIRELINE_BUDGET_MIN) * 0.5
                + (self.retardant_used_units / (total_max_cap * 2.0)).min(1.0) /* share of two full fleet loads */ * 0.5)
                * 100.0)
                .clamp(0.0, 100.0)
        } else {
            0.0
        };

        // Compute aggregate Rothermel (1972) surface-fire metrics across active firefront.
        let ambient_wind_mps = (self.weather.wind_speed_kmh / 3.6).max(0.0);
        let mut max_ros = 0.0f32;
        let mut max_intensity = 0.0f32;
        let mut max_flame_len = 0.0f32;
        let mut any_burnable = false;
        for &[fx, fy] in &active_fires {
            if let Some(cell) = self.terrain.cell(fx, fy) {
                let rh_eff = self
                    .fog
                    .effective_humidity(self.weather.rel_humidity, cell.elevation_m);
                let mf = WeatherState::fine_fuel_moisture_from_rh(rh_eff);
                let w = self.local_wind[fy * GRID_W + fx];
                let w_mps = ((w[0] * w[0] + w[1] * w[1]).sqrt() / 3.6).max(0.0);
                let out = rothermel::evaluate_cell(cell.fuel_type, mf, w_mps, cell.slope_rad);
                if out.burnable {
                    any_burnable = true;
                    if out.ros_m_min > max_ros {
                        max_ros = out.ros_m_min;
                    }
                    if out.intensity_kw_m > max_intensity {
                        max_intensity = out.intensity_kw_m;
                    }
                    if out.flame_len_m > max_flame_len {
                        max_flame_len = out.flame_len_m;
                    }
                }
            }
        }
        let rothermel_metrics = RothermelMetricsDto {
            max_ros_m_min: max_ros,
            max_intensity_kw_m: max_intensity,
            max_flame_len_m: max_flame_len,
            length_to_breadth: rothermel::length_to_breadth(ambient_wind_mps),
            suppression_class: rothermel::suppression_class_for(max_flame_len, any_burnable)
                .to_string(),
            contiguous_line_m: self.firebreaks_list.len() as f32 * CELL_SIZE_M,
        };

        // Sparse arrays strictly capped at MAX_WS_CELLS = 1500
        let burn_prob_sparse = pack_sparse_capped(&self.burn_prob, 0.05, MAX_WS_CELLS);
        let entropy_sparse = if self.fog.enabled {
            pack_sparse_capped(&self.entropy, 0.25, MAX_WS_CELLS)
        } else {
            Vec::new()
        };
        let active_fires_capped = cap_coords(active_fires, MAX_WS_CELLS);
        let firebreaks_capped = cap_coords(self.firebreaks_list.clone(), MAX_WS_CELLS);

        // Alerts
        let mut alerts = Vec::new();
        if self.fog.comms_blackout {
            alerts.push(AlertDto {
                level: "WARN".to_string(),
                msg: "OFFLINE MESH: central comms blackout simulated; events queued in TacticalDelta log.".to_string(),
            });
        }
        if !acoustic_triggers.is_empty() {
            alerts.push(AlertDto {
                level: "WARN".to_string(),
                msg: format!(
                    "{} non-directional acoustic crackle trigger(s) active (ratio >= 2.5).",
                    acoustic_triggers.len()
                ),
            });
        }
        if self
            .burn_prob
            .iter()
            .enumerate()
            .any(|(i, &p)| p >= 0.50 && self.terrain.cells[i].fuel_type == FuelClass::Shola)
        {
            alerts.push(AlertDto {
                level: "ALERT".to_string(),
                msg: "Simulated firefront encroaching on sheltered Shola patch.".to_string(),
            });
        }

        let prop_label = self.propensity_source.display_label().to_string();

        let telemetry = TelemetryDto {
            sim_time_min: self.tick as f32 * SIM_INTERVAL_MIN,
            inference_ms: self.last_inference_ms,
            mc_rollouts_per_sec,
            memory_mb: estimate_engine_ram_mb(self.rollouts_count),
            fog_mode: self.fog.enabled,
            comms_blackout: self.fog.comms_blackout,
            propensity_source: self.propensity_source,
            propensity_label: prop_label.clone(),
            fine_fuel_moisture: self.weather.fine_fuel_moisture(),
            fireline_budget_used_min: self.fireline_budget_used_min,
            fireline_budget_total_min: FIRELINE_BUDGET_MIN,
        };

        let frame = WsTickFrame {
            tick: self.tick,
            telemetry,
            metrics: MetricsDto {
                hectares_burned_protected: ha_prot,
                hectares_burned_uncontrolled: ha_unctrl,
                hectares_saved: ha_saved,
                containment_pct,
                spread_reduction_pct,
                containment_time_min: self.containment_time_min,
                baseline_containment_time_min: self.baseline_containment_time_min,
                total_travel_distance_m,
                resource_consumption_pct,
                retardant_used_units: self.retardant_used_units,
                firebreaks_cut_count: self.firebreaks_list.len(),
                head_attack_burned_ha: head_burned_ha,
                burned_delta_ha: head_burned_ha - ha_prot,
                head_attack_containment_time_min: self.head_attack.containment_min,
                containment_delta_min: self
                    .head_attack
                    .containment_min
                    .zip(self.containment_time_min)
                    .map(|(head, planned)| head - planned),
                head_attack_resource_units: head_resource_units,
                resource_delta_units: head_resource_units - planned_resource_units,
            },
            rothermel: rothermel_metrics,
            propensity_source: self.propensity_source,
            propensity_label: prop_label,
            burn_prob_sparse,
            entropy_sparse,
            active_fires: active_fires_capped,
            firebreaks: firebreaks_capped,
            acoustic_triggers,
            agents,
            alerts,
        };
        self.last_frame = Some(frame.clone());
        frame
    }
}

fn estimate_engine_ram_mb(rollouts: usize) -> f32 {
    // Protected + uncontrolled rollouts: 3 bytes/cell * 65536 * 2 ensembles + terrain/buffers
    let rollout_bytes = rollouts * 2 * NUM_CELLS * 3;
    let base_bytes = 24 * 1024 * 1024;
    ((rollout_bytes + base_bytes) as f32) / (1024.0 * 1024.0)
}

fn pack_sparse_capped(values: &[f32], threshold: f32, max_cells: usize) -> Vec<[f32; 3]> {
    let mut hits = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if v.is_finite() && v >= threshold {
            hits.push([(i % GRID_W) as f32, (i / GRID_W) as f32, v]);
        }
    }
    if hits.len() <= max_cells {
        return hits;
    }
    // Keep highest-value cells first so critical fire contour is preserved.
    hits.sort_by(|a, b| b[2].partial_cmp(&a[2]).unwrap_or(Ordering::Equal));
    hits.truncate(max_cells);
    hits
}

fn cap_coords(mut coords: Vec<[usize; 2]>, max_cells: usize) -> Vec<[usize; 2]> {
    if coords.len() <= max_cells {
        return coords;
    }
    let step = (coords.len() as f32 / max_cells as f32).ceil() as usize;
    let mut out = Vec::with_capacity(max_cells);
    let mut seen = HashSet::with_capacity(max_cells);
    for c in coords.drain(..).step_by(step.max(1)) {
        if seen.insert(c) {
            out.push(c);
            if out.len() >= max_cells {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{GridCell, SUBTILE_CRS};

    fn tiny_terrain(w: usize, h: usize, fuel: FuelClass) -> TerrainGrid {
        TerrainGrid {
            width: w,
            height: h,
            cell_size_m: 50.0,
            crs: SUBTILE_CRS.to_string(),
            cells: vec![
                GridCell {
                    elevation_m: 1700.0,
                    slope_rad: 0.0,
                    aspect_rad: 0.0,
                    fuel_type: fuel,
                    dist_road_m: 200.0,
                    dist_settlement_m: 500.0,
                    corridor_priority: 1.0,
                    lantana_adjacent: false,
                };
                w * h
            ],
        }
    }

    #[test]
    fn shola_moisture_depletion_never_underflows() {
        assert_eq!(deplete_shola_moisture(0, 10.0), 0);
        assert_eq!(deplete_shola_moisture(50, 5.0), 0);
        assert_eq!(deplete_shola_moisture(1000, 1.0), 750);
    }

    #[test]
    fn dispatch_changes_when_only_the_forecast_changes() {
        let unit = FireUnit::default_fleet().remove(0);
        let mut forecast = DispatchForecast {
            scenario_id: "test".into(),
            observation_step: 18,
            cells: vec![DispatchCell::default(); NUM_CELLS],
        };
        forecast.cells[1] = DispatchCell {
            active: 0.8,
            affected: 0.9,
            new_30m: 0.05,
            new_60m: 0.08,
        };
        let claimed = HashSet::new();
        let before = planner_target(&forecast, &unit, &claimed, &[], 90.0);
        forecast.cells[1] = DispatchCell::default();
        forecast.cells[GRID_W] = DispatchCell {
            active: 0.8,
            affected: 0.9,
            new_30m: 0.05,
            new_60m: 0.08,
        };
        let after = planner_target(&forecast, &unit, &claimed, &[], 90.0);
        assert_eq!(before, Some(1));
        assert_eq!(after, Some(GRID_W));
    }

    #[test]
    fn paired_random_draw_is_independent_of_candidate_order() {
        let first = cell_random(123, 7, 42);
        let _other = cell_random(123, 7, 99);
        assert_eq!(first, cell_random(123, 7, 42));
        assert_ne!(first, cell_random(123, 8, 42));
    }

    #[test]
    fn greedy_fireline_filters_non_cuttable_and_respects_budget() {
        let mut terrain = tiny_terrain(5, 5, FuelClass::Grassland);
        terrain.cells[1 * 5 + 2].fuel_type = FuelClass::Shola;
        terrain.cells[2 * 5 + 1].fuel_type = FuelClass::Water;
        terrain.cells[2 * 5 + 3].fuel_type = FuelClass::Road;
        terrain.cells[3 * 5 + 2].fuel_type = FuelClass::Settlement;

        let mut burn_prob = vec![0.20; 25];
        burn_prob[2 * 5 + 2] = 0.90; // center hot cell

        let (chosen, spent) = select_greedy_fireline(&terrain, &burn_prob, FIRELINE_BUDGET_MIN);
        assert!(!chosen.is_empty());
        assert!(spent <= FIRELINE_BUDGET_MIN);
        for idx in chosen {
            assert!(terrain.cells[idx].fuel_type.is_cuttable());
            assert!(terrain.cells[idx].fuel_type.cut_cost_min() > 0.0);
        }
    }

    #[test]
    fn ca_math_respects_moisture_and_fog_spike() {
        let dry_p = pairwise_spread_prob(
            FuelClass::Grassland,
            1700.0,
            1750.0,
            1.0,
            0.15,
            0.8,
            [20.0, 0.0],
            [1.0, 0.0],
            0,
            false,
        );
        let fog_wet_p = pairwise_spread_prob(
            FuelClass::Grassland,
            1700.0,
            1750.0,
            1.0,
            0.70,
            0.8,
            [20.0, 0.0],
            [1.0, 0.0],
            0,
            false,
        );
        assert!(dry_p > fog_wet_p);
        assert!((0.0..=0.95).contains(&dry_p));
        assert!((0.0..=0.95).contains(&fog_wet_p));

        let shola_damped = pairwise_spread_prob(
            FuelClass::Shola,
            1700.0,
            1700.0,
            1.0,
            0.25,
            0.5,
            [0.0, 0.0],
            [1.0, 0.0],
            1000,
            false,
        );
        let shola_dry = pairwise_spread_prob(
            FuelClass::Shola,
            1700.0,
            1700.0,
            1.0,
            0.25,
            0.5,
            [0.0, 0.0],
            [1.0, 0.0],
            0,
            false,
        );
        assert!(shola_damped < shola_dry);
    }

    #[test]
    fn contiguous_fireline_stays_within_budget_and_zero_div_safe() {
        let terrain_empty = tiny_terrain(7, 7, FuelClass::Grassland);
        let burn_empty = vec![0.0; 49];
        let (c0, s0, m0) =
            select_contiguous_fireline(&terrain_empty, &burn_empty, FIRELINE_BUDGET_MIN);
        assert!(c0.is_empty());
        assert_eq!(s0, 0.0);
        assert_eq!(m0, 0.0);

        let mut terrain = tiny_terrain(7, 7, FuelClass::Grassland);
        terrain.cells[2 * 7 + 3].fuel_type = FuelClass::Shola;
        terrain.cells[3 * 7 + 2].fuel_type = FuelClass::Water;
        terrain.cells[3 * 7 + 4].fuel_type = FuelClass::Road;
        terrain.cells[4 * 7 + 3].fuel_type = FuelClass::Settlement;
        let mut burn_prob = vec![0.10; 49];
        burn_prob[3 * 7 + 3] = 0.90;

        let (chosen, spent, line_m) =
            select_contiguous_fireline(&terrain, &burn_prob, FIRELINE_BUDGET_MIN);
        assert!(!chosen.is_empty());
        assert!(spent <= FIRELINE_BUDGET_MIN);
        assert_eq!(line_m, chosen.len() as f32 * CELL_SIZE_M);
        for idx in chosen {
            assert!(terrain.cells[idx].fuel_type.is_cuttable());
        }
    }
}
