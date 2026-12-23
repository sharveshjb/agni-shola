//! Rothermel (1972) INT-115 surface-fire spread model with Scott & Burgan (2005)
//! RMRS-GTR-153 standard fuel models and exact US -> SI unit conversions.
//!
//! Outputs per cell:
//! - Rate of spread (`ros_m_min`, m/min)
//! - Byram's fireline intensity (`intensity_kw_m`, kW/m)
//! - Flame length (`flame_len_m = 0.0775 * I_B^0.46`, m)
//! - Anderson (1983) elliptical length-to-breadth ratio (`[1.0, 8.0]`)
//! - Suppression difficulty class string

use core_types::FuelClass;

/// `1 ton/acre = 2000 lb / 43560 ft²`.
pub const TONS_PER_ACRE_TO_LB_FT2: f32 = 2000.0 / 43_560.0;
/// `1 ft = 0.3048 m`.
pub const FT_TO_M: f32 = 0.3048;
/// `1 m/s = 196.8503937 ft/min`.
pub const MPS_TO_FT_MIN: f32 = 60.0 / 0.3048;
/// `1 Btu/(ft·s) = 1.05505585 kJ / (0.3048 m · s) = 3.461469 kW/m`.
pub const BTU_FT_S_TO_KW_M: f32 = 1.055_055_85 / 0.3048;

/// Standard Rothermel (1972) oven-dry particle density `rho_p` (lb/ft³).
pub const PARTICLE_DENSITY_LB_FT3: f32 = 32.0;
/// Standard low heat content `h` (Btu/lb).
pub const HEAT_CONTENT_BTU_LB: f32 = 8000.0;
/// Standard total mineral content `S_T` (fraction).
pub const TOTAL_MINERAL_CONTENT: f32 = 0.0555;
/// Standard effective (silica-free) mineral content `S_e` (fraction).
pub const EFFECTIVE_MINERAL_CONTENT: f32 = 0.010;

const SAV_10HR_FT_INV: f32 = 109.0;
const SAV_100HR_FT_INV: f32 = 30.0;

/// Scott & Burgan (2005) standard fuel model parameters (native US units).
#[derive(Debug, Clone, Copy)]
pub struct FuelModelParams {
    pub code: &'static str,
    pub burnable: bool,
    /// 1-hr dead fuel load (ton/acre).
    pub w0_1h: f32,
    /// 10-hr dead fuel load (ton/acre).
    pub w0_10h: f32,
    /// 100-hr dead fuel load (ton/acre).
    pub w0_100h: f32,
    /// Live herbaceous fuel load (ton/acre).
    pub w0_herb: f32,
    /// Live woody fuel load (ton/acre).
    pub w0_woody: f32,
    /// 1-hr dead surface-area-to-volume ratio (ft⁻¹).
    pub sav_1h: f32,
    /// Live herbaceous SAV ratio (ft⁻¹).
    pub sav_herb: f32,
    /// Live woody SAV ratio (ft⁻¹).
    pub sav_woody: f32,
    /// Fuel bed depth `delta` (ft).
    pub bed_depth_ft: f32,
    /// Dead fuel moisture of extinction `Mx` (fraction).
    pub mx_dead: f32,
    /// Midflame wind adjustment factor (dimensionless, 0..1).
    pub waf: f32,
    /// True for dynamic grass/shrub models where live herb cures into dead 1-hr.
    pub is_dynamic: bool,
}

/// Maps Nilgiris `FuelClass` to Scott & Burgan (2005) standard fuel models.
#[inline]
pub const fn fuel_model_for(fuel: FuelClass) -> FuelModelParams {
    match fuel {
        // GR2: Low Load, Dry Climate Grass
        FuelClass::Grassland => FuelModelParams {
            code: "GR2",
            burnable: true,
            w0_1h: 0.10,
            w0_10h: 0.0,
            w0_100h: 0.0,
            w0_herb: 1.00,
            w0_woody: 0.0,
            sav_1h: 2000.0,
            sav_herb: 1800.0,
            sav_woody: 0.0,
            bed_depth_ft: 1.0,
            mx_dead: 0.15,
            waf: 0.40,
            is_dynamic: true,
        },
        // SH5: High Load, Dry Climate Shrub (Lantana camara thicket)
        FuelClass::Lantana => FuelModelParams {
            code: "SH5",
            burnable: true,
            w0_1h: 3.60,
            w0_10h: 2.10,
            w0_100h: 0.0,
            w0_herb: 0.0,
            w0_woody: 2.90,
            sav_1h: 750.0,
            sav_herb: 0.0,
            sav_woody: 1600.0,
            bed_depth_ft: 6.0,
            mx_dead: 0.15,
            waf: 0.40,
            is_dynamic: false,
        },
        // TL3: Moderate Load Conifer/Exotic Litter (Eucalyptus & Acacia)
        FuelClass::Eucalyptus | FuelClass::Acacia => FuelModelParams {
            code: "TL3",
            burnable: true,
            w0_1h: 0.50,
            w0_10h: 2.20,
            w0_100h: 2.80,
            w0_herb: 0.0,
            w0_woody: 0.0,
            sav_1h: 2000.0,
            sav_herb: 0.0,
            sav_woody: 0.0,
            bed_depth_ft: 0.3,
            mx_dead: 0.20,
            waf: 0.25,
            is_dynamic: false,
        },
        // TU1: Low Load Humid Timber-Understory (Shola, Mx = 0.30)
        FuelClass::Shola => FuelModelParams {
            code: "TU1",
            burnable: true,
            w0_1h: 0.20,
            w0_10h: 0.90,
            w0_100h: 1.50,
            w0_herb: 0.20,
            w0_woody: 0.90,
            sav_1h: 2000.0,
            sav_herb: 1800.0,
            sav_woody: 1600.0,
            bed_depth_ft: 0.6,
            mx_dead: 0.30,
            waf: 0.20,
            is_dynamic: true,
        },
        // NB1/NB9: Non-burnable (Water, Road, Settlement)
        FuelClass::Water => non_burnable("NB8"),
        FuelClass::Road | FuelClass::Settlement => non_burnable("NB1"),
    }
}

const fn non_burnable(code: &'static str) -> FuelModelParams {
    FuelModelParams {
        code,
        burnable: false,
        w0_1h: 0.0,
        w0_10h: 0.0,
        w0_100h: 0.0,
        w0_herb: 0.0,
        w0_woody: 0.0,
        sav_1h: 0.0,
        sav_herb: 0.0,
        sav_woody: 0.0,
        bed_depth_ft: 0.0,
        mx_dead: 0.0,
        waf: 0.0,
        is_dynamic: false,
    }
}

/// Complete physical output of Rothermel (1972) evaluation for one cell.
#[derive(Debug, Clone, Copy)]
pub struct RothermelCellOutput {
    pub model_code: &'static str,
    pub burnable: bool,
    pub ros_m_min: f32,
    pub intensity_kw_m: f32,
    pub flame_len_m: f32,
    pub length_to_breadth: f32,
    pub suppression_class: &'static str,
    pub rho_b: f32,
    pub beta: f32,
    pub beta_op: f32,
    pub gamma_max: f32,
    pub gamma: f32,
    pub eta_m: f32,
    pub eta_s: f32,
    pub reaction_intensity_btu: f32,
    pub xi: f32,
    pub phi_w: f32,
    pub phi_s: f32,
}

impl RothermelCellOutput {
    fn non_burnable(code: &'static str) -> Self {
        Self {
            model_code: code,
            burnable: false,
            ros_m_min: 0.0,
            intensity_kw_m: 0.0,
            flame_len_m: 0.0,
            length_to_breadth: 1.0,
            suppression_class: "Non-Burnable",
            rho_b: 0.0,
            beta: 0.0,
            beta_op: 0.0,
            gamma_max: 0.0,
            gamma: 0.0,
            eta_m: 0.0,
            eta_s: 0.0,
            reaction_intensity_btu: 0.0,
            xi: 0.0,
            phi_w: 0.0,
            phi_s: 0.0,
        }
    }
}

/// Anderson (1983) elliptical length-to-breadth ratio clamped to `[1.0, 8.0]`.
#[inline]
pub fn length_to_breadth(u_mps: f32) -> f32 {
    let u = if u_mps.is_finite() {
        u_mps.max(0.0)
    } else {
        0.0
    };
    let raw = 0.936 * (0.2566 * u).exp() + 0.461 * (-0.1548 * u).exp() - 0.397;
    if raw.is_finite() {
        raw.clamp(1.0, 8.0)
    } else {
        1.0
    }
}

/// Byram (1959) SI flame length formula: `L = 0.0775 * I_B^0.46` (meters).
#[inline]
pub fn flame_length_from_intensity(intensity_kw_m: f32) -> f32 {
    if intensity_kw_m <= 0.0 || !intensity_kw_m.is_finite() {
        0.0
    } else {
        0.0775 * intensity_kw_m.powf(0.46)
    }
}

/// Suppression difficulty class from flame length (m).
#[inline]
pub const fn suppression_class_for(flame_len_m: f32, burnable: bool) -> &'static str {
    if !burnable {
        "Non-Burnable"
    } else if flame_len_m < 1.2 {
        "Hand Crew (<1.2m)"
    } else if flame_len_m <= 2.4 {
        "Engine / Dozer (1.2-2.4m)"
    } else {
        "Indirect / Aerial (>2.4m)"
    }
}

/// Rothermel (1972) moisture damping coefficient `eta_M`.
#[inline]
fn moisture_damping_coeff(moisture_frac: f32, mx: f32) -> f32 {
    if mx <= 1e-6 || !moisture_frac.is_finite() {
        return 0.0;
    }
    let r_m = (moisture_frac.max(0.0) / mx).min(1.0);
    let eta = 1.0 - 2.59 * r_m + 5.11 * r_m * r_m - 3.52 * r_m * r_m * r_m;
    if eta.is_finite() {
        eta.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Evaluates Rothermel (1972) INT-115 surface-fire equations for a single cell.
///
/// - `fuel`: Nilgiris `FuelClass` mapped to Scott & Burgan (2005) model.
/// - `moisture_frac`: fine dead fuel moisture fraction (e.g. `0.05..=0.40`).
/// - `wind_mps`: open 10-m / 20-ft directional wind speed component (m/s).
/// - `slope_rad`: uphill terrain slope angle in radians (`> 0` uphill, `<= 0` flat/downhill).
pub fn evaluate_cell(
    fuel: FuelClass,
    moisture_frac: f32,
    wind_mps: f32,
    slope_rad: f32,
) -> RothermelCellOutput {
    let model = fuel_model_for(fuel);
    if !model.burnable || model.bed_depth_ft <= 1e-6 {
        return RothermelCellOutput::non_burnable(model.code);
    }

    let m_d = if moisture_frac.is_finite() {
        moisture_frac.clamp(0.01, 1.50)
    } else {
        0.15
    };
    let u_mps = if wind_mps.is_finite() {
        wind_mps.max(0.0)
    } else {
        0.0
    };

    // Convert Scott & Burgan ton/acre fuel loads to lb/ft².
    let mut w_d1 = model.w0_1h * TONS_PER_ACRE_TO_LB_FT2;
    let w_d10 = model.w0_10h * TONS_PER_ACRE_TO_LB_FT2;
    let w_d100 = model.w0_100h * TONS_PER_ACRE_TO_LB_FT2;
    let mut w_lh = model.w0_herb * TONS_PER_ACRE_TO_LB_FT2;
    let w_lw = model.w0_woody * TONS_PER_ACRE_TO_LB_FT2;

    // Dynamic herbaceous curing transfers live herb load into dead 1-hr as fuel dries.
    if model.is_dynamic && w_lh > 0.0 {
        let cured = ((0.30 - m_d) / 0.22).clamp(0.0, 1.0);
        let transferred = w_lh * cured;
        w_d1 += transferred;
        w_lh -= transferred;
    }

    let w_dead = w_d1 + w_d10 + w_d100;
    let w_live = w_lh + w_lw;
    let w0_total = w_dead + w_live;
    if w0_total <= 1e-9 {
        return RothermelCellOutput::non_burnable(model.code);
    }

    // Surface areas per unit fuel-bed area (ft²/ft²).
    let a_d1 = (w_d1 * model.sav_1h) / PARTICLE_DENSITY_LB_FT3;
    let a_d10 = (w_d10 * SAV_10HR_FT_INV) / PARTICLE_DENSITY_LB_FT3;
    let a_d100 = (w_d100 * SAV_100HR_FT_INV) / PARTICLE_DENSITY_LB_FT3;
    let a_lh = (w_lh * model.sav_herb) / PARTICLE_DENSITY_LB_FT3;
    let a_lw = (w_lw * model.sav_woody) / PARTICLE_DENSITY_LB_FT3;

    let a_dead = a_d1 + a_d10 + a_d100;
    let a_live = a_lh + a_lw;
    let a_total = a_dead + a_live;
    if a_total <= 1e-9 {
        return RothermelCellOutput::non_burnable(model.code);
    }

    // Characteristic SAV ratio `sigma` (ft⁻¹) weighted by surface area fraction.
    let sigma_dead = if a_dead > 1e-9 {
        (a_d1 * model.sav_1h + a_d10 * SAV_10HR_FT_INV + a_d100 * SAV_100HR_FT_INV) / a_dead
    } else {
        model.sav_1h
    };
    let sigma_live = if a_live > 1e-9 {
        (a_lh * model.sav_herb + a_lw * model.sav_woody) / a_live
    } else {
        0.0
    };
    let sigma = ((a_dead * sigma_dead + a_live * sigma_live) / a_total).max(1.0);

    // Bulk density `rho_b` (lb/ft³) and packing ratios `beta`, `beta_op`.
    let rho_b = w0_total / model.bed_depth_ft;
    let beta = (rho_b / PARTICLE_DENSITY_LB_FT3).max(1e-6);
    let beta_op = 3.348 * sigma.powf(-0.8189);
    let beta_ratio = (beta / beta_op).max(1e-6);

    // Optimum and actual reaction velocity (min⁻¹).
    let sigma_15 = sigma.powf(1.5);
    let gamma_max = sigma_15 / (495.0 + 0.0594 * sigma_15);
    let a_exp = 133.0 * sigma.powf(-0.7913);
    let gamma = gamma_max * beta_ratio.powf(a_exp) * (a_exp * (1.0 - beta_ratio)).exp();

    // Moisture damping `eta_M` (dead + live weighted by surface-area fraction).
    let eta_m_dead = moisture_damping_coeff(m_d, model.mx_dead);
    let eta_m = if a_live > 1e-9 {
        let m_live = (0.30 + 2.0 * m_d).clamp(0.30, 1.50);
        let mx_live = (model.mx_dead * 3.0).max(0.90);
        let eta_m_live = moisture_damping_coeff(m_live, mx_live);
        ((a_dead * eta_m_dead + a_live * eta_m_live) / a_total).clamp(0.0, 1.0)
    } else {
        eta_m_dead
    };

    // Mineral damping `eta_S`.
    let eta_s = (0.174 * EFFECTIVE_MINERAL_CONTENT.powf(-0.19)).clamp(0.0, 1.0);

    // Net fuel load `w_n` (lb/ft²) and reaction intensity `I_R` (Btu/ft²·min).
    let w_n = w0_total * (1.0 - TOTAL_MINERAL_CONTENT);
    let reaction_intensity_btu = (gamma * w_n * HEAT_CONTENT_BTU_LB * eta_m * eta_s).max(0.0);

    // Propagating flux ratio `xi`.
    let xi = ((0.792 + 0.681 * sigma.sqrt()) * (beta + 0.1)).exp() / (192.0 + 0.2595 * sigma);

    // Wind factor `Phi_W = C * U^B * (beta / beta_op)^(-E)` (midflame wind in ft/min).
    let u_mid_ft_min = u_mps * model.waf * MPS_TO_FT_MIN;
    let u_eff = if reaction_intensity_btu > 0.0 {
        u_mid_ft_min.min(0.9 * reaction_intensity_btu)
    } else {
        0.0
    };
    let c_coeff = 7.47 * (-0.133 * sigma.powf(0.55)).exp();
    let b_exp = 0.02526 * sigma.powf(0.54);
    let e_exp = 0.715 * (-3.59e-4 * sigma).exp();
    let phi_w = if u_eff > 0.0 {
        c_coeff * u_eff.powf(b_exp) * beta_ratio.powf(-e_exp)
    } else {
        0.0
    };

    // Slope factor `Phi_S = 5.275 * beta^(-0.3) * tan(phi)^2` (uphill only).
    let tan_phi = if slope_rad.is_finite() && slope_rad > 0.0 {
        slope_rad.min(1.2).tan()
    } else {
        0.0
    };
    let phi_s = 5.275 * beta.powf(-0.3) * tan_phi * tan_phi;

    // Effective heating number `epsilon` and heat of preignition `Q_ig` (Btu/lb).
    let epsilon = (-138.0 / sigma).exp();
    let q_ig = 250.0 + 1116.0 * m_d;

    // Rate of Spread `R` (ft/min -> m/min).
    let denom = (rho_b * epsilon * q_ig).max(1e-9);
    let r_ft_min = (reaction_intensity_btu * xi * (1.0 + phi_w + phi_s)) / denom;
    let ros_m_min = if r_ft_min.is_finite() && r_ft_min > 0.0 {
        r_ft_min * FT_TO_M
    } else {
        0.0
    };

    // Residence time `t_r = 384 / sigma` (min) and Byram's fireline intensity `I_B` (kW/m).
    let t_r_min = 384.0 / sigma;
    let i_b_btu_ft_s = (reaction_intensity_btu * t_r_min) * r_ft_min / 60.0;
    let intensity_kw_m = if i_b_btu_ft_s.is_finite() && i_b_btu_ft_s > 0.0 {
        i_b_btu_ft_s * BTU_FT_S_TO_KW_M
    } else {
        0.0
    };

    let flame_len_m = flame_length_from_intensity(intensity_kw_m);
    let lb = length_to_breadth(u_mps);
    let suppression_class = suppression_class_for(flame_len_m, true);

    RothermelCellOutput {
        model_code: model.code,
        burnable: true,
        ros_m_min,
        intensity_kw_m,
        flame_len_m,
        length_to_breadth: lb,
        suppression_class,
        rho_b,
        beta,
        beta_op,
        gamma_max,
        gamma,
        eta_m,
        eta_s,
        reaction_intensity_btu,
        xi,
        phi_w,
        phi_s,
    }
}

/// Converts physical rate of spread `ros_m_min` into a per-tick (`dt_min`) cell-to-cell
/// probabilistic transition chance across `cell_size_m * dist_factor`.
#[inline]
pub fn ros_to_spread_prob(ros_m_min: f32, cell_size_m: f32, dt_min: f32, dist_factor: f32) -> f32 {
    if ros_m_min <= 0.0 || !ros_m_min.is_finite() {
        return 0.0;
    }
    let span = (cell_size_m * dist_factor).max(1.0);
    // Expected fraction of cell traversed in one tick, mapped through a smooth hazard rate.
    let frac = (ros_m_min * dt_min) / span;
    let p = 1.0 - (-2.2 * frac).exp();
    if p.is_finite() {
        p.clamp(0.0, 0.95)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gr2_wind_driven_ros_exceeds_zero_wind() {
        let zero_wind = evaluate_cell(FuelClass::Grassland, 0.06, 0.0, 0.0);
        let windy = evaluate_cell(FuelClass::Grassland, 0.06, 6.0, 0.0);
        assert_eq!(zero_wind.model_code, "GR2");
        assert!(zero_wind.ros_m_min > 0.0);
        assert!(
            windy.ros_m_min > zero_wind.ros_m_min,
            "expected windy ROS ({}) > zero-wind ROS ({})",
            windy.ros_m_min,
            zero_wind.ros_m_min
        );
        assert!(windy.phi_w > 0.0);
        assert!(windy.length_to_breadth > zero_wind.length_to_breadth);
    }

    #[test]
    fn sh5_intensity_exceeds_tu1_under_dry_conditions() {
        let sh5 = evaluate_cell(FuelClass::Lantana, 0.06, 5.0, 0.10);
        let tu1 = evaluate_cell(FuelClass::Shola, 0.06, 5.0, 0.10);
        assert_eq!(sh5.model_code, "SH5");
        assert_eq!(tu1.model_code, "TU1");
        assert!(
            sh5.intensity_kw_m > tu1.intensity_kw_m,
            "expected SH5 intensity ({}) > TU1 intensity ({})",
            sh5.intensity_kw_m,
            tu1.intensity_kw_m
        );
        assert!(sh5.flame_len_m > tu1.flame_len_m);
    }

    #[test]
    fn flame_length_matches_byram_formula() {
        let out = evaluate_cell(FuelClass::Lantana, 0.07, 4.0, 0.05);
        let expected = 0.0775 * out.intensity_kw_m.powf(0.46);
        assert!((out.flame_len_m - expected).abs() < 1e-4);
        assert_eq!(flame_length_from_intensity(0.0), 0.0);
    }

    #[test]
    fn non_burnable_classes_return_zero() {
        for fuel in [FuelClass::Water, FuelClass::Road, FuelClass::Settlement] {
            let out = evaluate_cell(fuel, 0.05, 10.0, 0.30);
            assert!(!out.burnable);
            assert_eq!(out.ros_m_min, 0.0);
            assert_eq!(out.intensity_kw_m, 0.0);
            assert_eq!(out.flame_len_m, 0.0);
            assert_eq!(out.suppression_class, "Non-Burnable");
        }
    }
}
