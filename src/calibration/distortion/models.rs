//! Distortion model fitting (`RadialOptical`, `SmoothSpline`, `BowZ`, `PerModule`).

use crate::detector::spline::{Surface, bspline_basis};
use crate::poni::Poni;

use super::solver::{solve_huber_irls_dense, solve_huber_irls_sparse, solve_spd};
use super::{
    DistortionError, DistortionField, DistortionModel, DistortionObservation, ModuleOffset,
    ObsPoint, build_observations_multi,
};

// ---------- Model dispatch ----------

pub(super) fn fit_model_multi(
    observations: &[DistortionObservation<'_>],
    active_per_obs: &[Vec<usize>],
    dim1: usize,
    dim2: usize,
    ponis: &[Poni],
    model: &DistortionModel,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    let obs = build_observations_multi(observations, active_per_obs, ponis);
    fit_from_obs(&obs, dim1, dim2, &ponis[0], model, huber_c_px)
}

pub(super) fn fit_from_obs(
    obs: &[ObsPoint],
    dim1: usize,
    dim2: usize,
    ref_poni: &Poni,
    model: &DistortionModel,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    if obs.len() < 12 {
        return Err(DistortionError::InsufficientPoints(
            "too few valid observations".into(),
        ));
    }
    match model {
        DistortionModel::RadialOptical { max_order } => {
            fit_radial_optical(obs, dim1, dim2, ref_poni, *max_order, huber_c_px)
        }
        DistortionModel::SmoothSpline {
            grid_nx,
            grid_ny,
            smoothness,
        } => fit_smooth_spline(obs, dim1, dim2, *grid_nx, *grid_ny, *smoothness, huber_c_px),
        DistortionModel::BowZ {
            max_degree,
            smoothness,
        } => fit_bow_z(obs, dim1, dim2, *max_degree, *smoothness, huber_c_px),
        DistortionModel::PerModule {
            module_height,
            module_width,
            gap_height,
            gap_width,
            fit_rotation,
            fit_z,
            regularization,
        } => fit_per_module(
            obs,
            dim1,
            dim2,
            *module_height,
            *module_width,
            *gap_height,
            *gap_width,
            *fit_rotation,
            *fit_z,
            *regularization,
            huber_c_px,
        ),
    }
}

// ---------- Model 1: RadialOptical ----------

fn radial_optical_basis_radial(rho: f64, phi: f64, max_order: usize) -> Vec<f64> {
    let order = max_order.clamp(3, 7);
    let mut b = Vec::with_capacity(12);
    // Purely radial pincushion/barrel terms: ρ³, ρ⁵, (ρ⁷)
    b.push(rho.powi(3));
    if order >= 5 {
        b.push(rho.powi(5));
    }
    if order >= 7 {
        b.push(rho.powi(7));
    }
    // Anisotropic / astigmatic / trefoil / quadrafoil terms orthogonal to
    // rigid PONI modes (1, cos φ, sin φ, ρ, ρ² cos φ, ρ² sin φ):
    let r2 = rho * rho;
    let r3 = r2 * rho;
    b.push(r2 * (2.0 * phi).cos());
    b.push(r2 * (2.0 * phi).sin());
    b.push(r3 * (2.0 * phi).cos());
    b.push(r3 * (2.0 * phi).sin());
    b.push(r3 * (3.0 * phi).cos());
    b.push(r3 * (3.0 * phi).sin());
    if order >= 5 {
        let r4 = r2 * r2;
        b.push(r4 * (2.0 * phi).cos());
        b.push(r4 * (2.0 * phi).sin());
        b.push(r4 * (4.0 * phi).cos());
        b.push(r4 * (4.0 * phi).sin());
    }
    b
}

pub(super) fn eval_radial_optical(
    center_d1: f64,
    center_d2: f64,
    r_scale: f64,
    max_order: usize,
    coeffs: &[f64],
    d1: f64,
    d2: f64,
) -> (f64, f64) {
    let dy = d1 - center_d1;
    let dx = d2 - center_d2;
    let r = dy.hypot(dx);
    if r < 1e-9 {
        return (0.0, 0.0);
    }
    let rho = r / r_scale;
    let phi = dy.atan2(dx);
    let basis = radial_optical_basis_radial(rho, phi, max_order);
    let dr: f64 = basis.iter().zip(coeffs.iter()).map(|(b, c)| b * c).sum();
    (dr * (dy / r), dr * (dx / r))
}

fn fit_radial_optical(
    obs: &[ObsPoint],
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    max_order: usize,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    let order = max_order.clamp(3, 7);
    let center_d1 = poni.poni1 / poni.pixel1 - 0.5;
    let center_d2 = poni.poni2 / poni.pixel2 - 0.5;
    let r_scale = (0.5 * (dim1 as f64).hypot(dim2 as f64)).max(1.0);
    let n_params = radial_optical_basis_radial(0.5, 0.0, order).len();

    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(obs.len());
    let mut rhs: Vec<f64> = Vec::with_capacity(obs.len());
    for o in obs {
        let dy = o.d1 - center_d1;
        let dx = o.d2 - center_d2;
        let r = dy.hypot(dx).max(1e-6);
        let rho = r / r_scale;
        let phi = dy.atan2(dx);
        let radial_dir_proj = o.u1 * (dy / r) + o.u2 * (dx / r);
        let mut row = radial_optical_basis_radial(rho, phi, order);
        for v in &mut row {
            *v *= radial_dir_proj;
        }
        rows.push(row);
        rhs.push(o.rhs_px);
    }

    let reg = vec![1e-4; n_params];
    let coeffs = solve_huber_irls_dense(&rows, &rhs, &reg, None, huber_c_px)?;
    Ok(DistortionField::RadialOptical {
        center_d1,
        center_d2,
        r_scale,
        max_order: order,
        coeffs,
    })
}

// ---------- Model 2: SmoothSpline ----------

pub(super) fn clamped_uniform_knots(lo: f64, hi: f64, n_ctrl: usize) -> Vec<f64> {
    let n = n_ctrl.max(4);
    let mut t = Vec::with_capacity(n + 4);
    for _ in 0..4 {
        t.push(lo);
    }
    let n_int = n - 4;
    for k in 1..=n_int {
        t.push(lo + (hi - lo) * (k as f64) / ((n_int + 1) as f64));
    }
    for _ in 0..4 {
        t.push(hi);
    }
    t
}

/// Build the thin-plate bending energy penalty matrix `P` (second differences
/// `D_xx`, `D_xy`, `D_yy`) for one `nx × ny` B-spline surface.
fn add_bending_penalty(
    h: &mut [f64],
    total_n: usize,
    offset: usize,
    nx: usize,
    ny: usize,
    lambda: f64,
) {
    let mut add_stencil = |terms: &[(usize, f64)], weight: f64| {
        for &(i, ci) in terms {
            for &(j, cj) in terms {
                h[(offset + i) * total_n + (offset + j)] += weight * ci * cj;
            }
        }
    };
    // D_xx along fast/x axis
    for ix in 1..nx.saturating_sub(1) {
        for iy in 0..ny {
            let idx = |a: usize, b: usize| a * ny + b;
            add_stencil(
                &[
                    (idx(ix - 1, iy), 1.0),
                    (idx(ix, iy), -2.0),
                    (idx(ix + 1, iy), 1.0),
                ],
                lambda,
            );
        }
    }
    // D_yy along slow/y axis
    for ix in 0..nx {
        for iy in 1..ny.saturating_sub(1) {
            let idx = |a: usize, b: usize| a * ny + b;
            add_stencil(
                &[
                    (idx(ix, iy - 1), 1.0),
                    (idx(ix, iy), -2.0),
                    (idx(ix, iy + 1), 1.0),
                ],
                lambda,
            );
        }
    }
    // 2 * D_xy mixed twist
    for ix in 0..nx.saturating_sub(1) {
        for iy in 0..ny.saturating_sub(1) {
            let idx = |a: usize, b: usize| a * ny + b;
            add_stencil(
                &[
                    (idx(ix, iy), 1.0),
                    (idx(ix + 1, iy), -1.0),
                    (idx(ix, iy + 1), -1.0),
                    (idx(ix + 1, iy + 1), 1.0),
                ],
                2.0 * lambda,
            );
        }
    }
    // Mild zero-order ridge suppresses the unobservable tangential nullspace
    // and anchors unobserved corners smoothly near zero.
    let ridge = (1e-3 * lambda).max(1e-6);
    for k in 0..(nx * ny) {
        h[(offset + k) * total_n + (offset + k)] += ridge;
    }
}

/// Add a weak gauge-fixing penalty on the 3 global rigid-body modes of the
/// `SmoothSpline` control-point grid (mean `d1` translation, mean `d2`
/// translation, and global rigid rotation) plus a mild discrete-curl floor
/// `∂(δd₁)/∂d₂ − ∂(δd₂)/∂d₁`.
///
/// On a single centered exposure, observations only constrain the radial
/// component `δ · r̂`: a global rigid rotation `(δd₁, δd₂) = α(x − x̄, −(y − ȳ))`
/// has both zero radial component and zero second-difference bending energy, so
/// without gauge fixing it can drift freely into a multi-pixel swirl. Purely
/// radial optical fields have identically zero curl and zero projection onto
/// the rotation mode, while the weights are kept mild enough that multi-exposure
/// fits with shifted beam centers still recover real local twists and shears
/// accurately.
#[allow(clippy::too_many_arguments)]
fn add_rigid_gauge_and_curl_penalty(
    h: &mut [f64],
    total_n: usize,
    nx: usize,
    ny: usize,
    tx: &[f64],
    ty: &[f64],
    dim1: usize,
    dim2: usize,
    lambda: f64,
) {
    let n_surf = nx * ny;
    let idx = |ix: usize, iy: usize| ix * ny + iy;

    // Centered Greville abscissae for the clamped cubic B-spline control grid,
    // scaled isotropically so aspect ratio is preserved for rigid rotation.
    let gx: Vec<f64> = (0..nx)
        .map(|ix| (tx[ix + 1] + tx[ix + 2] + tx[ix + 3]) / 3.0)
        .collect();
    let gy: Vec<f64> = (0..ny)
        .map(|iy| (ty[iy + 1] + ty[iy + 2] + ty[iy + 3]) / 3.0)
        .collect();
    let x_mean = gx.iter().sum::<f64>() / (nx as f64);
    let y_mean = gy.iter().sum::<f64>() / (ny as f64);
    let scale = (0.5 * (dim1.max(dim2) as f64)).max(1.0);
    let u: Vec<f64> = gx.iter().map(|&x| (x - x_mean) / scale).collect();
    let v: Vec<f64> = gy.iter().map(|&y| (y - y_mean) / scale).collect();

    // Rank-1 helper: H += weight * (vec ⊗ vec) where `vec` is unit-normalized.
    let mut add_unit_mode = |mode: &[f64], weight: f64| {
        let norm2: f64 = mode.iter().map(|&x| x * x).sum();
        if norm2 <= 1e-24 || weight <= 0.0 {
            return;
        }
        let scale_w = weight / norm2;
        for i in 0..total_n {
            let mi = mode[i];
            if mi == 0.0 {
                continue;
            }
            let row = i * total_n;
            let wmi = scale_w * mi;
            for j in 0..total_n {
                let mj = mode[j];
                if mj != 0.0 {
                    h[row + j] += wmi * mj;
                }
            }
        }
    };

    // 1 & 2. Weak mean-translation gauge: ∑ c_d1 = 0, ∑ c_d2 = 0.
    let mut mode_ty = vec![0.0_f64; total_n];
    let mut mode_tx = vec![0.0_f64; total_n];
    // 3. Global rigid-rotation gauge: ∑ (u_i · c_d1 − v_j · c_d2) = 0.
    let mut mode_rot = vec![0.0_f64; total_n];
    for (ix, &ui) in u.iter().enumerate() {
        for (iy, &vj) in v.iter().enumerate() {
            let k = idx(ix, iy);
            mode_ty[k] = 1.0;
            mode_tx[n_surf + k] = 1.0;
            mode_rot[k] = ui;
            mode_rot[n_surf + k] = -vj;
        }
    }
    let w_trans = (0.5 * lambda).max(1e-3);
    let w_rot = (10.0 * lambda).max(1e-1);
    add_unit_mode(&mode_ty, w_trans);
    add_unit_mode(&mode_tx, w_trans);
    add_unit_mode(&mode_rot, w_rot);

    // 4. Mild discrete curl floor on each grid cell:
    //    ω = ∂(δd₁)/∂d₂ − ∂(δd₂)/∂d₁ ≈ 0.
    //    Identically zero for all purely radial distortion fields, suppresses
    //    higher-order tangential nullspace swirl on single-exposure grids.
    let dx = (dim2 as f64) / ((nx - 1).max(1) as f64);
    let dy = (dim1 as f64) / ((ny - 1).max(1) as f64);
    let h_avg = 0.5 * (dx + dy);
    let ax = 0.5 * h_avg / dx.max(1e-9);
    let ay = 0.5 * h_avg / dy.max(1e-9);
    let w_curl = (0.01 * lambda).max(1e-5);

    for ix in 0..nx.saturating_sub(1) {
        for iy in 0..ny.saturating_sub(1) {
            let k00 = idx(ix, iy);
            let k10 = idx(ix + 1, iy);
            let k01 = idx(ix, iy + 1);
            let k11 = idx(ix + 1, iy + 1);
            let terms = [
                // +∂(δd₁)/∂d₂
                (k00, -ax),
                (k01, -ax),
                (k10, ax),
                (k11, ax),
                // −∂(δd₂)/∂d₁
                (n_surf + k00, ay),
                (n_surf + k10, ay),
                (n_surf + k01, -ay),
                (n_surf + k11, -ay),
            ];
            for &(i, ci) in &terms {
                let row = i * total_n;
                let wci = w_curl * ci;
                for &(j, cj) in &terms {
                    h[row + j] += wci * cj;
                }
            }
        }
    }
}

fn fit_smooth_spline(
    obs: &[ObsPoint],
    dim1: usize,
    dim2: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: f64,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    if !smoothness.is_finite() || smoothness <= 0.0 {
        return Err(DistortionError::InvalidInput(
            "smoothness must be positive and finite".into(),
        ));
    }
    let nx = grid_nx.clamp(4, 20);
    let ny = grid_ny.clamp(4, 20);
    let tx = clamped_uniform_knots(0.0, dim2 as f64, nx);
    let ty = clamped_uniform_knots(0.0, dim1 as f64, ny);
    let n_surf = nx * ny;
    let total_n = 2 * n_surf;

    // Precompute sparse 16-tap B-spline basis per observation for fast IRLS.
    let mut sparse_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(obs.len());
    let mut rhs: Vec<f64> = Vec::with_capacity(obs.len());
    for o in obs {
        let (ix, bx) = bspline_basis(&tx, o.d2);
        let (iy, by) = bspline_basis(&ty, o.d1);
        let mut entries = Vec::with_capacity(32);
        for (a, &wx) in bx.iter().enumerate() {
            for (b, &wy) in by.iter().enumerate() {
                let w = wx * wy;
                if w.abs() > 1e-15 {
                    let k = (ix + a) * ny + (iy + b);
                    entries.push((k, o.u1 * w)); // δd₁ surface
                    entries.push((n_surf + k, o.u2 * w)); // δd₂ surface
                }
            }
        }
        sparse_rows.push(entries);
        rhs.push(o.rhs_px);
    }

    // Scale bending penalty proportionally to observation density per control cell
    // so `smoothness = 1.0` gives gentle regularization across both sparse and
    // dense ring sets without over-smoothing real optical warps.
    let lambda = 0.05 * smoothness * (obs.len() as f64 / n_surf as f64).max(1.0);
    let mut penalty = vec![0.0_f64; total_n * total_n];
    add_bending_penalty(&mut penalty, total_n, 0, nx, ny, lambda);
    add_bending_penalty(&mut penalty, total_n, n_surf, nx, ny, lambda);
    add_rigid_gauge_and_curl_penalty(&mut penalty, total_n, nx, ny, &tx, &ty, dim1, dim2, lambda);

    let coeffs = solve_huber_irls_sparse(&sparse_rows, &rhs, total_n, &penalty, huber_c_px)?;

    Ok(DistortionField::SmoothSpline {
        surface_d1: Surface {
            x: tx.clone(),
            y: ty.clone(),
            coefficients: coeffs[..n_surf].to_vec(),
        },
        surface_d2: Surface {
            x: tx,
            y: ty,
            coefficients: coeffs[n_surf..].to_vec(),
        },
    })
}

pub(super) fn fit_bspline_surface_ls(
    tx: &[f64],
    ty: &[f64],
    xs: &[f64],
    ys: &[f64],
    vals: &[f64],
    ridge: f64,
) -> Result<Vec<f64>, String> {
    let nx = tx.len() - 4;
    let ny = ty.len() - 4;
    let n = nx * ny;
    let mut h = vec![0.0_f64; n * n];
    let mut g = vec![0.0_f64; n];
    for ((&x, &y), &val) in xs.iter().zip(ys.iter()).zip(vals.iter()) {
        let (ix, bx) = bspline_basis(tx, x);
        let (iy, by) = bspline_basis(ty, y);
        let mut idx_w = [(0usize, 0.0_f64); 16];
        let mut cnt = 0usize;
        for (a, &wx) in bx.iter().enumerate() {
            for (b, &wy) in by.iter().enumerate() {
                let w = wx * wy;
                if w.abs() > 1e-15 {
                    idx_w[cnt] = ((ix + a) * ny + (iy + b), w);
                    cnt += 1;
                }
            }
        }
        for &(i, wi) in &idx_w[..cnt] {
            g[i] += wi * val;
            for &(j, wj) in &idx_w[..cnt] {
                h[i * n + j] += wi * wj;
            }
        }
    }
    for i in 0..n {
        h[i * n + i] += ridge;
    }
    solve_spd(&mut h, &mut g, n).map_err(|e| e.to_string())?;
    Ok(g)
}

// ---------- Model 3: BowZ ----------

fn fit_bow_z(
    obs: &[ObsPoint],
    dim1: usize,
    dim2: usize,
    max_degree: usize,
    smoothness: f64,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    let deg_max = max_degree.clamp(2, 5);
    let center_d1 = 0.5 * dim1 as f64;
    let center_d2 = 0.5 * dim2 as f64;
    let scale_d1 = (0.5 * dim1 as f64).max(1.0);
    let scale_d2 = (0.5 * dim2 as f64).max(1.0);
    let mut n_terms = 0usize;
    for d in 2..=deg_max {
        n_terms += d + 1;
    }

    // Scale δz in millimetres inside the linear system for good conditioning.
    const Z_SCALE: f64 = 1e-3;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(obs.len());
    let mut rhs: Vec<f64> = Vec::with_capacity(obs.len());
    for o in obs {
        let x = (o.d2 - center_d2) / scale_d2;
        let y = (o.d1 - center_d1) / scale_d1;
        let mut row = Vec::with_capacity(n_terms);
        for d in 2..=deg_max {
            for ix in 0..=d {
                let iy = d - ix;
                row.push(o.uz * Z_SCALE * x.powi(ix as i32) * y.powi(iy as i32));
            }
        }
        rows.push(row);
        rhs.push(o.rhs_px);
    }

    let reg = vec![smoothness.max(1e-8); n_terms];
    let mut coeffs = solve_huber_irls_dense(&rows, &rhs, &reg, None, huber_c_px)?;
    for c in &mut coeffs {
        *c *= Z_SCALE;
    }
    Ok(DistortionField::BowZ {
        center_d1,
        center_d2,
        scale_d1,
        scale_d2,
        max_degree: deg_max,
        coeffs,
    })
}

// ---------- Model 4: PerModule ----------

#[allow(clippy::too_many_arguments)]
pub(super) fn module_index(
    d1: f64,
    d2: f64,
    module_height: usize,
    module_width: usize,
    gap_height: usize,
    gap_width: usize,
    n_mod_rows: usize,
    n_mod_cols: usize,
) -> Option<usize> {
    if !d1.is_finite()
        || !d2.is_finite()
        || d1 < 0.0
        || d2 < 0.0
        || module_height == 0
        || module_width == 0
    {
        return None;
    }
    let pitch_r = module_height + gap_height;
    let pitch_c = module_width + gap_width;
    let r = d1.floor() as usize;
    let c = d2.floor() as usize;
    let mr = r / pitch_r;
    let mc = c / pitch_c;
    if mr >= n_mod_rows || mc >= n_mod_cols {
        return None;
    }
    if (r % pitch_r) >= module_height || (c % pitch_c) >= module_width {
        return None;
    }
    Some(mr * n_mod_cols + mc)
}

#[inline]
pub(super) fn module_displacement_at_grid(
    off: &ModuleOffset,
    grid_r: f64,
    grid_c: f64,
    module_height: usize,
    module_width: usize,
    gap_height: usize,
    gap_width: usize,
) -> (f64, f64) {
    if off.rot_rad == 0.0 {
        return (off.dd1_px, off.dd2_px);
    }
    let pitch_r = (module_height + gap_height) as f64;
    let pitch_c = (module_width + gap_width) as f64;
    let cr = (off.row_index as f64) * pitch_r + 0.5 * (module_height as f64);
    let cc = (off.col_index as f64) * pitch_c + 0.5 * (module_width as f64);
    let dr = grid_r - cr;
    let dc = grid_c - cc;
    let (sin_t, cos_t) = off.rot_rad.sin_cos();
    (
        off.dd1_px + (cos_t - 1.0) * dr - sin_t * dc,
        off.dd2_px + sin_t * dr + (cos_t - 1.0) * dc,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_per_module(
    obs: &[ObsPoint],
    dim1: usize,
    dim2: usize,
    module_height: usize,
    module_width: usize,
    gap_height: usize,
    gap_width: usize,
    fit_rotation: bool,
    fit_z: bool,
    regularization: f64,
    huber_c_px: f64,
) -> Result<DistortionField, DistortionError> {
    if module_height == 0 || module_width == 0 {
        return Err(DistortionError::InvalidInput(
            "module_height and module_width must be positive".into(),
        ));
    }
    let pitch_r = module_height + gap_height;
    let pitch_c = module_width + gap_width;
    let n_mod_rows = (dim1 + gap_height).div_ceil(pitch_r).max(1);
    let n_mod_cols = (dim2 + gap_width).div_ceil(pitch_c).max(1);
    let n_mods = n_mod_rows * n_mod_cols;
    let rot_offset = 2usize;
    let z_offset = 2 + usize::from(fit_rotation);
    let stride = 2 + usize::from(fit_rotation) + usize::from(fit_z);
    let total_n = n_mods * stride;
    const Z_SCALE: f64 = 1e-3;
    let rot_scale = 0.5 * (module_height as f64).hypot(module_width as f64).max(1.0);

    let mut counts = vec![0usize; n_mods];
    let mut sparse_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(obs.len());
    let mut rhs: Vec<f64> = Vec::with_capacity(obs.len());
    for o in obs {
        if let Some(m) = module_index(
            o.d1,
            o.d2,
            module_height,
            module_width,
            gap_height,
            gap_width,
            n_mod_rows,
            n_mod_cols,
        ) {
            counts[m] += 1;
            let base = m * stride;
            let mut entries = Vec::with_capacity(stride);
            entries.push((base, o.u1));
            entries.push((base + 1, o.u2));
            if fit_rotation {
                let mr = m / n_mod_cols;
                let mc = m % n_mod_cols;
                let cr = (mr * pitch_r) as f64 + 0.5 * (module_height as f64);
                let cc = (mc * pitch_c) as f64 + 0.5 * (module_width as f64);
                let dr = (o.d1 + 0.5) - cr;
                let dc = (o.d2 + 0.5) - cc;
                entries.push((base + rot_offset, (-o.u1 * dc + o.u2 * dr) / rot_scale));
            }
            if fit_z {
                entries.push((base + z_offset, o.uz * Z_SCALE));
            }
            sparse_rows.push(entries);
            rhs.push(o.rhs_px);
        }
    }
    if sparse_rows.len() < 12 {
        return Err(DistortionError::InsufficientPoints(
            "too few control points fell inside active modules".into(),
        ));
    }

    // Diagonal ridge + weak zero-mean gauge penalty on translation components
    // (dd1, dd2, and dz if enabled), restricted to populated modules so empty
    // modules stay at 0. Do not zero-mean penalize rot_rad alone (all modules
    // could share a twist relative to their own centers); instead, when fitting
    // rotation across 2+ populated modules, penalize the coupled rigid array
    // rotation mode around the array centroid (dd1 = -dc·α, dd2 = +dr·α,
    // rot = +R·α), which is unobservable from powder rings / absorbed into
    // per-exposure PONI shifts.
    let reg = regularization.max(1e-6);
    let mut penalty = vec![0.0_f64; total_n * total_n];
    for i in 0..total_n {
        penalty[i * total_n + i] += reg;
    }
    let populated: Vec<usize> = (0..n_mods).filter(|&m| counts[m] > 0).collect();
    if populated.len() > 1 {
        let gauge_w = 1.0 / (populated.len() as f64);
        let mut gauge_comps = Vec::with_capacity(3);
        gauge_comps.push(0);
        gauge_comps.push(1);
        if fit_z {
            gauge_comps.push(z_offset);
        }
        for comp in gauge_comps {
            for &m1 in &populated {
                for &m2 in &populated {
                    penalty[(m1 * stride + comp) * total_n + (m2 * stride + comp)] += gauge_w;
                }
            }
        }
        if fit_rotation {
            let mut cr_mean = 0.0_f64;
            let mut cc_mean = 0.0_f64;
            let mod_centers: Vec<(usize, f64, f64)> = populated
                .iter()
                .map(|&m| {
                    let mr = m / n_mod_cols;
                    let mc = m % n_mod_cols;
                    let cr = (mr * pitch_r) as f64 + 0.5 * (module_height as f64);
                    let cc = (mc * pitch_c) as f64 + 0.5 * (module_width as f64);
                    cr_mean += cr;
                    cc_mean += cc;
                    (m, cr, cc)
                })
                .collect();
            let inv_p = 1.0 / (populated.len() as f64);
            cr_mean *= inv_p;
            cc_mean *= inv_p;

            let mut rot_mode = vec![0.0_f64; total_n];
            let mut norm2 = 0.0_f64;
            for &(m, cr, cc) in &mod_centers {
                let base = m * stride;
                let dr = cr - cr_mean;
                let dc = cc - cc_mean;
                rot_mode[base] = -dc;
                rot_mode[base + 1] = dr;
                rot_mode[base + rot_offset] = rot_scale;
                norm2 += dc * dc + dr * dr + rot_scale * rot_scale;
            }
            if norm2 > 1e-24 {
                let inv_norm2 = 1.0 / norm2;
                for &(m1, _, _) in &mod_centers {
                    let b1 = m1 * stride;
                    for c1 in [0, 1, rot_offset] {
                        let i = b1 + c1;
                        let wi = rot_mode[i] * inv_norm2;
                        for &(m2, _, _) in &mod_centers {
                            let b2 = m2 * stride;
                            for c2 in [0, 1, rot_offset] {
                                let j = b2 + c2;
                                penalty[i * total_n + j] += wi * rot_mode[j];
                            }
                        }
                    }
                }
            }
        }
    }

    let coeffs = solve_huber_irls_sparse(&sparse_rows, &rhs, total_n, &penalty, huber_c_px)?;
    let mut offsets = Vec::with_capacity(n_mods);
    for mr in 0..n_mod_rows {
        for mc in 0..n_mod_cols {
            let m = mr * n_mod_cols + mc;
            let base = m * stride;
            let has_pts = counts[m] > 0;
            offsets.push(ModuleOffset {
                row_index: mr,
                col_index: mc,
                dd1_px: if has_pts { coeffs[base] } else { 0.0 },
                dd2_px: if has_pts { coeffs[base + 1] } else { 0.0 },
                rot_rad: if has_pts && fit_rotation {
                    coeffs[base + rot_offset] / rot_scale
                } else {
                    0.0
                },
                dz_m: if has_pts && fit_z {
                    coeffs[base + z_offset] * Z_SCALE
                } else {
                    0.0
                },
                n_points: counts[m],
            });
        }
    }

    Ok(DistortionField::PerModule {
        module_height,
        module_width,
        gap_height,
        gap_width,
        n_mod_rows,
        n_mod_cols,
        offsets,
    })
}
