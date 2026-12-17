//! Spatial detector distortion estimation from powder calibration rings.
//!
//! Given a converged [`Poni`] and ring control points [`CalibrationPoints`]
//! (e.g. from [`super::extract_ring_peaks`], [`super::refine_image`], or manual
//! picking), estimates systematic detector spatial distortion and converts the
//! result directly into a [`crate::detector::spline::Spline`] (Fit2D / pyFAI
//! `.spline` format) or a [`crate::detector::Detector`] (`PixelMap::Corners`
//! for 3D bow / per-module models).
//!
//! ## Observability & Gauge Freedom
//!
//! Powder Debye–Scherrer rings measure the **radial** component of detector
//! distortion (`∂2θ/∂d₁ · δd₁ + ∂2θ/∂d₂ · δd₂ + ∂2θ/∂z · δz ≈ 2θ_target − 2θ_0`),
//! and are invariant to purely tangential twist along the rings. The lowest-order
//! radial modes are degenerate with rigid `(distance, poni1, poni2, rot1, rot2)`,
//! so each model excludes or regularizes rigid modes and optionally alternates
//! PONI re-refinement with distortion fitting.
//!
//! ## Supported Models
//!
//! - [`DistortionModel::RadialOptical`]: radial pincushion/barrel (`r³, r⁵, ...`)
//!   plus low-order anisotropic/astigmatic/coma terms for CCDs and fiber-optic tapers.
//! - [`DistortionModel::SmoothSpline`]: regularized 2D cubic tensor-product
//!   B-spline displacement `(δd₁, δd₂)` matching [`crate::detector::spline::Spline`].
//! - [`DistortionModel::BowZ`]: smooth out-of-plane detector bow `δz(d₁, d₂)`
//!   (degree `2..=max_degree`, excluding constant/tilt) for large flat panels.
//! - [`DistortionModel::PerModule`]: rigid `(Δd₁, Δd₂)` (plus optional
//!   in-plane rotation `Δθ_z` and out-of-plane `Δz`) per tile for multi-module
//!   detectors (Pilatus, Eiger, Jungfrau).

use std::fmt;
use std::sync::Arc;

use rayon::prelude::*;

use crate::detector::spline::{Spline, Surface};
use crate::detector::{Detector, PixelMap};
use crate::geometry::Geometry;
use crate::geometry::math::{TrigonometricConstants, f_tth, f_x1, f_x2, f_x3};
use crate::poni::Poni;

use super::calibrant::Calibrant;
use super::refinement::{CalibrationOptions, CalibrationPoints, Loss, ParamMask, refine};

mod invert;
mod models;
mod solver;
#[cfg(test)]
mod tests;

pub(crate) use invert::{invert_detector_pixel, invert_distortion_pixel};
use models::{
    clamped_uniform_knots, eval_radial_optical, fit_bspline_surface_ls, fit_from_obs,
    fit_model_multi, module_displacement_at_grid, module_index,
};

/// Spatial distortion parameterization to fit from ring residuals.
#[derive(Debug, Clone, PartialEq)]
pub enum DistortionModel {
    /// Optical / fiber-optic taper distortion: radial pincushion/barrel
    /// (`r³, r⁵, …` up to `max_order`, clamped to `3..=7`) plus low-order
    /// anisotropic harmonic terms (`r² cos/sin 2φ`, `r³ cos/sin 3φ`, …).
    RadialOptical {
        /// Maximum radial polynomial order (default `5`, valid `3..=7`).
        max_order: usize,
    },
    /// Regularized 2D cubic tensor-product B-spline displacement field
    /// `(δd₁, δd₂)` in pixels — directly compatible with Fit2D / pyFAI `.spline`.
    SmoothSpline {
        /// Number of spline control points along fast/col (`d2`) axis (default `8`, `>= 4`).
        grid_nx: usize,
        /// Number of spline control points along slow/row (`d1`) axis (default `8`, `>= 4`).
        grid_ny: usize,
        /// Second-difference bending-energy smoothness weight (default `1.0`, `> 0`).
        smoothness: f64,
    },
    /// Smooth out-of-plane detector bow `δz(d₁, d₂)` in metres (polynomial
    /// terms of total degree `2..=max_degree`, excluding constant/tilt which
    /// are degenerate with `distance, rot1, rot2`).
    BowZ {
        /// Maximum polynomial degree (default `3`, valid `2..=5`).
        max_degree: usize,
        /// Mild ridge regularization weight (default `1e-3`).
        smoothness: f64,
    },
    /// Per-module rigid offsets `(Δd₁, Δd₂)` (and optional in-plane rotation
    /// `Δθ_z` and out-of-plane `Δz`) for tiled multi-module detectors
    /// (Pilatus, Eiger, Jungfrau).
    PerModule {
        /// Height of each active module in pixels (slow/row axis).
        module_height: usize,
        /// Width of each active module in pixels (fast/col axis).
        module_width: usize,
        /// Inter-module gap height in pixels (slow/row axis).
        gap_height: usize,
        /// Inter-module gap width in pixels (fast/col axis).
        gap_width: usize,
        /// Also fit per-module in-plane rotation `Δθ_z` (radians) around each module's nominal
        /// center (small-angle linearized fit; positive rotates `+d₁` toward `+d₂`, i.e. CCW on
        /// screen; single-exposure global rotation is gauge-fixed, so multiple shifted beam-center
        /// exposures are recommended when identifying a uniform array rotation).
        fit_rotation: bool,
        /// Also fit per-module out-of-plane offset `Δz` in metres.
        fit_z: bool,
        /// Ridge regularization weight keeping poorly-constrained modules near 0
        /// (default `1e-2`).
        regularization: f64,
    },
}

impl Default for DistortionModel {
    fn default() -> Self {
        Self::SmoothSpline {
            grid_nx: 8,
            grid_ny: 8,
            smoothness: 1.0,
        }
    }
}

/// Configuration for [`estimate_distortion`].
#[derive(Debug, Clone)]
pub struct DistortionOptions {
    /// Distortion model family and hyperparameters.
    pub model: DistortionModel,
    /// Huber IRLS threshold in pixels (default `1.5` px).
    pub huber_c_px: f64,
    /// Alternate PONI re-refinement with distortion fitting so rigid
    /// `(distance, poni1, poni2, rot1, rot2)` absorb all rigid modes (default `true`).
    pub refine_poni: bool,
    /// Parameter mask used when `refine_poni` is `true` (`rot3` is always kept fixed).
    pub refine_mask: ParamMask,
    /// Number of cross-validation folds for out-of-sample `cv_rms_px` and
    /// `significant` gating (default `5`; `0` disables CV).
    pub cv_folds: usize,
}

impl Default for DistortionOptions {
    fn default() -> Self {
        let mut refine_mask = ParamMask::fix_wavelength();
        refine_mask.rot3 = false;
        Self {
            model: DistortionModel::default(),
            huber_c_px: 1.5,
            refine_poni: true,
            refine_mask,
            cv_folds: 5,
        }
    }
}

/// Rigid alignment offset fitted for one detector tile in [`DistortionModel::PerModule`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleOffset {
    /// Module grid index along slow/row axis (`0..n_mod_rows`).
    pub row_index: usize,
    /// Module grid index along fast/col axis (`0..n_mod_cols`).
    pub col_index: usize,
    /// Fitted slow/row shift `Δd₁` in pixels.
    pub dd1_px: f64,
    /// Fitted fast/col shift `Δd₂` in pixels.
    pub dd2_px: f64,
    /// Fitted in-plane rotation `Δθ_z` in radians around the module center (`0.0` when `fit_rotation == false`).
    /// Positive values rotate `+d₁` (+row) toward `+d₂` (+col).
    pub rot_rad: f64,
    /// Fitted out-of-plane shift `Δz` in metres (`0.0` when `fit_z == false`).
    pub dz_m: f64,
    /// Number of calibration control points that fell on this module.
    pub n_points: usize,
}

/// Fitted spatial distortion field, evaluable at arbitrary detector pixel
/// coordinates and convertible into a [`Spline`] or [`Detector`].
#[derive(Debug, Clone)]
pub enum DistortionField {
    RadialOptical {
        center_d1: f64,
        center_d2: f64,
        r_scale: f64,
        max_order: usize,
        coeffs: Vec<f64>,
    },
    SmoothSpline {
        /// Slow/row displacement `δd₁(col, row)` in pixels.
        surface_d1: Surface,
        /// Fast/col displacement `δd₂(col, row)` in pixels.
        surface_d2: Surface,
    },
    BowZ {
        center_d1: f64,
        center_d2: f64,
        scale_d1: f64,
        scale_d2: f64,
        max_degree: usize,
        /// Polynomial coefficients in metres for `(x^i y^j)` with `2 <= i+j <= max_degree`.
        coeffs: Vec<f64>,
    },
    PerModule {
        module_height: usize,
        module_width: usize,
        gap_height: usize,
        gap_width: usize,
        n_mod_rows: usize,
        n_mod_cols: usize,
        offsets: Vec<ModuleOffset>,
    },
}

impl DistortionField {
    /// Evaluate the in-plane pixel displacement `(δd₁, δd₂)` (slow/row, fast/col)
    /// at detector pixel coordinate `(d1, d2)`.
    pub fn displacement_px(&self, d1: f64, d2: f64) -> (f64, f64) {
        match self {
            Self::RadialOptical {
                center_d1,
                center_d2,
                r_scale,
                max_order,
                coeffs,
            } => eval_radial_optical(*center_d1, *center_d2, *r_scale, *max_order, coeffs, d1, d2),
            Self::SmoothSpline {
                surface_d1,
                surface_d2,
            } => (surface_d1.evaluate(d2, d1), surface_d2.evaluate(d2, d1)),
            Self::BowZ { .. } => (0.0, 0.0),
            Self::PerModule {
                module_height,
                module_width,
                gap_height,
                gap_width,
                n_mod_rows,
                n_mod_cols,
                offsets,
            } => {
                if let Some(m) = module_index(
                    d1,
                    d2,
                    *module_height,
                    *module_width,
                    *gap_height,
                    *gap_width,
                    *n_mod_rows,
                    *n_mod_cols,
                ) {
                    module_displacement_at_grid(
                        &offsets[m],
                        d1 + 0.5,
                        d2 + 0.5,
                        *module_height,
                        *module_width,
                        *gap_height,
                        *gap_width,
                    )
                } else {
                    (0.0, 0.0)
                }
            }
        }
    }

    /// Evaluate the out-of-plane displacement `δz` in metres at `(d1, d2)`.
    pub fn dz_m(&self, d1: f64, d2: f64) -> f64 {
        match self {
            Self::BowZ {
                center_d1,
                center_d2,
                scale_d1,
                scale_d2,
                max_degree,
                coeffs,
            } => {
                let x = (d2 - center_d2) / scale_d2;
                let y = (d1 - center_d1) / scale_d1;
                let mut sum = 0.0;
                let mut idx = 0usize;
                for deg in 2..=*max_degree {
                    for ix in 0..=deg {
                        let iy = deg - ix;
                        sum += coeffs[idx] * x.powi(ix as i32) * y.powi(iy as i32);
                        idx += 1;
                    }
                }
                sum
            }
            Self::PerModule {
                module_height,
                module_width,
                gap_height,
                gap_width,
                n_mod_rows,
                n_mod_cols,
                offsets,
            } => {
                if let Some(m) = module_index(
                    d1,
                    d2,
                    *module_height,
                    *module_width,
                    *gap_height,
                    *gap_width,
                    *n_mod_rows,
                    *n_mod_cols,
                ) {
                    offsets[m].dz_m
                } else {
                    0.0
                }
            }
            Self::RadialOptical { .. } | Self::SmoothSpline { .. } => 0.0,
        }
    }

    /// Convert a smooth in-plane distortion field (`SmoothSpline` or
    /// `RadialOptical`) into a validated Fit2D / pyFAI [`Spline`].
    ///
    /// Returns `Err` for 3D / discontinuous models (`BowZ`, `PerModule`), which
    /// should use [`Self::to_detector`] (`PixelMap::Corners`) instead.
    pub fn to_spline(
        &self,
        dim1: usize,
        dim2: usize,
        pixel1: f64,
        pixel2: f64,
    ) -> Result<Spline, String> {
        let region = [0.0, 0.0, dim2 as f64, dim1 as f64];
        let pixels_um = [pixel2 * 1e6, pixel1 * 1e6];
        match self {
            Self::SmoothSpline {
                surface_d1,
                surface_d2,
            } => {
                // Shift knots by +0.5 so `Detector::position` (which evaluates
                // the spline at pixel centers `d + 0.5`) matches the pixel-index
                // coordinates `d` used during fitting.
                let shift_surface = |s: &Surface| Surface {
                    x: s.x.iter().map(|&k| k + 0.5).collect(),
                    y: s.y.iter().map(|&k| k + 0.5).collect(),
                    coefficients: s.coefficients.clone(),
                };
                let sx = shift_surface(surface_d2);
                let sy = shift_surface(surface_d1);
                let grid = (dim1.max(dim2) as f64) / ((sx.x.len() - 4).max(1) as f64);
                Spline::from_surfaces(region, pixels_um, grid, sx, sy)
            }
            Self::RadialOptical { .. } => {
                // Project the smooth radial-optical field onto a 12×12 cubic
                // B-spline grid via exact least-squares on a 32×32 sample grid,
                // shifted by +0.5 to match `Detector::position` pixel centers.
                let nx = 12usize;
                let ny = 12usize;
                let tx = clamped_uniform_knots(0.5, dim2 as f64 + 0.5, nx);
                let ty = clamped_uniform_knots(0.5, dim1 as f64 + 0.5, ny);
                let mut xs = Vec::with_capacity(32 * 32);
                let mut ys = Vec::with_capacity(32 * 32);
                let mut d1_vals = Vec::with_capacity(32 * 32);
                let mut d2_vals = Vec::with_capacity(32 * 32);
                for ir in 0..32 {
                    let y = 0.5 + (ir as f64 / 31.0) * dim1 as f64;
                    for ic in 0..32 {
                        let x = 0.5 + (ic as f64 / 31.0) * dim2 as f64;
                        let (dd1, dd2) = self.displacement_px(y - 0.5, x - 0.5);
                        xs.push(x);
                        ys.push(y);
                        d1_vals.push(dd1);
                        d2_vals.push(dd2);
                    }
                }
                let coeff_d1 = fit_bspline_surface_ls(&tx, &ty, &xs, &ys, &d1_vals, 1e-8)?;
                let coeff_d2 = fit_bspline_surface_ls(&tx, &ty, &xs, &ys, &d2_vals, 1e-8)?;
                let surf_x = Surface {
                    x: tx,
                    y: ty.clone(),
                    coefficients: coeff_d2,
                };
                let surf_y = Surface {
                    x: surf_x.x.clone(),
                    y: ty,
                    coefficients: coeff_d1,
                };
                let grid = (dim1.max(dim2) as f64) / (nx as f64);
                Spline::from_surfaces(region, pixels_um, grid, surf_x, surf_y)
            }
            Self::BowZ { .. } => {
                Err("BowZ is a 3D out-of-plane distortion; use to_detector() instead".into())
            }
            Self::PerModule { .. } => Err(
                "PerModule is a discontinuous tile distortion; use to_detector() instead".into(),
            ),
        }
    }

    /// Build a [`Detector`] carrying this distortion field:
    /// - `SmoothSpline` / `RadialOptical`: attaches a [`Spline`] to `base` (or
    ///   a new custom detector).
    /// - `BowZ` / `PerModule`: populates `PixelMap::Corners` with exact 3D
    ///   `[z, slow, fast]` pixel corners in metres.
    pub fn to_detector(
        &self,
        dim1: usize,
        dim2: usize,
        pixel1: f64,
        pixel2: f64,
        base: Option<&Detector>,
    ) -> Result<Detector, String> {
        let mut det = match base {
            Some(b) => b.clone(),
            None => Detector::custom(pixel1, pixel2),
        };
        det.pixel1 = pixel1;
        det.pixel2 = pixel2;
        det.max_shape = Some([dim1, dim2]);

        match self {
            Self::SmoothSpline { .. } | Self::RadialOptical { .. } => {
                let sp = self.to_spline(dim1, dim2, pixel1, pixel2)?;
                det.spline = Some(Arc::new(sp));
                det.validate()?;
                Ok(det)
            }
            Self::BowZ { .. } => {
                // Precompute the (dim1 + 1) × (dim2 + 1) corner vertex grid in
                // parallel so every interior corner is evaluated once instead of 4×.
                // Shift by -0.5 to match pixel-index coordinates used in fitting.
                let stride = dim2 + 1;
                let grid: Vec<[f64; 3]> = (0..=dim1)
                    .into_par_iter()
                    .flat_map_iter(|r| {
                        let rc = r as f64;
                        (0..=dim2).map(move |c| {
                            let cc = c as f64;
                            let dz = self.dz_m(rc - 0.5, cc - 0.5);
                            if let Some(b) = base {
                                let p = b.position([dim1, dim2], rc, cc);
                                [p[0] + dz, p[1], p[2]]
                            } else {
                                [dz, rc * pixel1, cc * pixel2]
                            }
                        })
                    })
                    .collect();
                let corners: Vec<[[f64; 3]; 4]> = (0..dim1)
                    .into_par_iter()
                    .flat_map_iter(|r| {
                        let g = &grid;
                        (0..dim2).map(move |c| {
                            [
                                g[r * stride + c],
                                g[(r + 1) * stride + c],
                                g[(r + 1) * stride + c + 1],
                                g[r * stride + c + 1],
                            ]
                        })
                    })
                    .collect();
                det.spline = None;
                // `base.position` already applied `base.orientation`; reset to
                // identity orientation (3) so corners are not flipped twice.
                det.orientation = 3;
                det.map = PixelMap::Corners {
                    shape: [dim1, dim2],
                    values: Arc::new(corners),
                };
                det.validate()?;
                Ok(det)
            }
            Self::PerModule {
                module_height,
                module_width,
                gap_height,
                gap_width,
                n_mod_rows,
                n_mod_cols,
                offsets,
            } => {
                let corners: Vec<[[f64; 3]; 4]> = (0..dim1)
                    .into_par_iter()
                    .flat_map_iter(|r| {
                        let r0 = r as f64;
                        let r1 = r0 + 1.0;
                        (0..dim2).map(move |c| {
                            let c0 = c as f64;
                            let c1 = c0 + 1.0;
                            let mod_idx = module_index(
                                r0 + 0.5,
                                c0 + 0.5,
                                *module_height,
                                *module_width,
                                *gap_height,
                                *gap_width,
                                *n_mod_rows,
                                *n_mod_cols,
                            );
                            let dz = mod_idx.map(|m| offsets[m].dz_m).unwrap_or(0.0);
                            let make_corner = |rc: f64, cc: f64| -> [f64; 3] {
                                let (dd1, dd2) = mod_idx
                                    .map(|m| {
                                        module_displacement_at_grid(
                                            &offsets[m],
                                            rc,
                                            cc,
                                            *module_height,
                                            *module_width,
                                            *gap_height,
                                            *gap_width,
                                        )
                                    })
                                    .unwrap_or((0.0, 0.0));
                                if let Some(b) = base {
                                    let p = b.position([dim1, dim2], rc, cc);
                                    [p[0] + dz, p[1] + dd1 * pixel1, p[2] + dd2 * pixel2]
                                } else {
                                    [dz, (rc + dd1) * pixel1, (cc + dd2) * pixel2]
                                }
                            };
                            [
                                make_corner(r0, c0),
                                make_corner(r1, c0),
                                make_corner(r1, c1),
                                make_corner(r0, c1),
                            ]
                        })
                    })
                    .collect();
                det.spline = None;
                det.orientation = 3;
                det.map = PixelMap::Corners {
                    shape: [dim1, dim2],
                    values: Arc::new(corners),
                };
                det.validate()?;
                Ok(det)
            }
        }
    }
}

/// One calibration exposure contributing to [`estimate_distortion_multi`].
///
/// Combining multiple exposures measured at different detector positions
/// (`poni1`, `poni2`, `distance`) or wavelengths breaks single-position
/// tangential and rigid-PONI degeneracies because rings cross the same pixels
/// at different angles and `2θ` values.
#[derive(Debug, Clone, Copy)]
pub struct DistortionObservation<'a> {
    pub points: &'a CalibrationPoints,
    pub poni: &'a Poni,
    pub calibrant: &'a Calibrant,
}

/// Result of [`estimate_distortion`] or [`estimate_distortion_multi`].
#[derive(Debug, Clone)]
pub struct DistortionResult {
    /// Re-refined PONI of the first observation (unchanged if `options.refine_poni == false`).
    pub poni: Poni,
    /// Re-refined PONI for every input observation (length 1 for [`estimate_distortion`]).
    pub ponis: Vec<Poni>,
    /// Model configuration that was fitted.
    pub model: DistortionModel,
    /// Fitted distortion field.
    pub field: DistortionField,
    /// Radial 2θ RMS before distortion correction (radians).
    pub rms_before_rad: f64,
    /// Radial 2θ RMS after distortion correction (radians).
    pub rms_after_rad: f64,
    /// Radial residual RMS before distortion correction (pixels).
    pub rms_before_px: f64,
    /// Radial residual RMS after distortion correction (pixels).
    pub rms_after_px: f64,
    /// Out-of-sample K-fold cross-validated radial RMS (pixels); equals
    /// `rms_after_px` if `cv_folds < 2`.
    pub cv_rms_px: f64,
    /// Whether the distortion correction produces a statistically meaningful
    /// out-of-sample improvement (`cv_rms_px < 0.95 * rms_before_px`).
    pub significant: bool,
    /// Maximum in-plane displacement magnitude across the control points (pixels).
    pub max_displacement_px: f64,
    /// Number of valid ring-assigned control points used.
    pub n_points_used: usize,
    /// Signed radial residual per input point before correction (pixels; `0.0` for unassigned).
    pub point_residuals_before_px: Vec<f64>,
    /// Signed radial residual per input point after correction (pixels; `0.0` for unassigned).
    pub point_residuals_after_px: Vec<f64>,
    /// Per-module fitted offsets (populated for [`DistortionModel::PerModule`]).
    pub module_offsets: Vec<ModuleOffset>,
}

/// Failure modes for [`estimate_distortion`].
#[derive(Debug, Clone)]
pub enum DistortionError {
    InvalidInput(String),
    InsufficientPoints(String),
    Singular(String),
}

impl fmt::Display for DistortionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid distortion input: {msg}"),
            Self::InsufficientPoints(msg) => write!(f, "insufficient control points: {msg}"),
            Self::Singular(msg) => write!(f, "singular distortion system: {msg}"),
        }
    }
}

impl std::error::Error for DistortionError {}

/// One 2D diffraction image exposure for [`estimate_distortion_image_multi`].
#[derive(Clone, Copy)]
pub struct DistortionImageObservation<'a> {
    pub image: &'a [f64],
    pub dim1: usize,
    pub dim2: usize,
    pub mask: Option<&'a [bool]>,
    pub poni: &'a Poni,
    pub calibrant: &'a Calibrant,
}

/// Configuration for [`estimate_distortion_image`] and
/// [`estimate_distortion_image_multi`].
#[derive(Debug, Clone)]
pub struct DistortionImageOptions {
    /// Underlying distortion model, IRLS, PONI refinement, and CV settings.
    pub distortion: DistortionOptions,
    /// Number of iterative `(re-pick along distorted rings → fit distortion)`
    /// passes (default `3`, clamped to `1..=6`). Pass 0 uses the undistorted
    /// PONI; passes `1..n_passes` project rings through the current
    /// [`DistortionField`] so outer rings with large (> 4 px) distortion stay
    /// centered inside the radial search window.
    pub n_passes: usize,
    /// Maximum calibrant ring index to consider (default `100`).
    pub max_ring_index: usize,
    /// Optional cap on number of rings; `None` (default) uses all visible rings
    /// up to `max_ring_index`.
    pub max_rings: Option<usize>,
    /// Base azimuthal sampling density around each ring (default `72`).
    pub n_azimuth: usize,
    /// Optional explicit intensity ceiling; `None` auto-detects saturation plateaus.
    pub intensity_limit: Option<f64>,
    /// Optional fixed radial search half-width in pixels; `None` shrinks
    /// progressively (`8 → 6 → 4 px`) across passes.
    pub search_half_width_px: Option<usize>,
}

impl Default for DistortionImageOptions {
    fn default() -> Self {
        Self {
            distortion: DistortionOptions::default(),
            n_passes: 3,
            max_ring_index: 100,
            max_rings: None,
            n_azimuth: 72,
            intensity_limit: None,
            search_half_width_px: None,
        }
    }
}

/// Output of [`estimate_distortion_image`] / [`estimate_distortion_image_multi`].
#[derive(Debug, Clone)]
pub struct DistortionImageResult {
    /// Final distortion fit from the last re-picking pass.
    pub distortion: DistortionResult,
    /// Final re-picked control points for each input image exposure.
    pub points: Vec<CalibrationPoints>,
    /// Number of rings with control points on each input image exposure.
    pub n_rings: Vec<usize>,
    /// Baseline undistorted radial RMS (pixels) from pass 0 before any
    /// distortion-guided re-picking.
    pub initial_rms_px: f64,
    /// Number of re-picking passes actually completed.
    pub n_passes_completed: usize,
}

/// Iteratively pick ring peaks from a 2D image and estimate spatial detector
/// distortion, re-projecting rings through the fitted [`DistortionField`] on
/// each pass so outer rings with large (> 4 px) distortion are pulled in cleanly.
#[allow(clippy::too_many_arguments)]
pub fn estimate_distortion_image(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    poni: &Poni,
    calibrant: &Calibrant,
    options: &DistortionImageOptions,
) -> Result<DistortionImageResult, DistortionError> {
    estimate_distortion_image_multi(
        &[DistortionImageObservation {
            image,
            dim1,
            dim2,
            mask,
            poni,
            calibrant,
        }],
        options,
    )
}

/// Multi-exposure version of [`estimate_distortion_image`]: precomputes the
/// DoG residual and local noise grid once per image, then alternates
/// distortion-guided ring re-picking across all exposures with
/// [`estimate_distortion_multi`].
pub fn estimate_distortion_image_multi(
    observations: &[DistortionImageObservation<'_>],
    options: &DistortionImageOptions,
) -> Result<DistortionImageResult, DistortionError> {
    if observations.is_empty() {
        return Err(DistortionError::InsufficientPoints(
            "no image observations provided".into(),
        ));
    }
    let dim1 = observations[0].dim1;
    let dim2 = observations[0].dim2;
    if dim1 == 0 || dim2 == 0 {
        return Err(DistortionError::InvalidInput(
            "detector dimensions must be positive".into(),
        ));
    }
    let explicit_upper = options
        .intensity_limit
        .filter(|v| v.is_finite() && *v > 0.0);

    let mut prepared = Vec::with_capacity(observations.len());
    let mut cur_ponis = Vec::with_capacity(observations.len());
    for (e, obs) in observations.iter().enumerate() {
        if obs.dim1 != dim1 || obs.dim2 != dim2 {
            return Err(DistortionError::InvalidInput(format!(
                "observation {e} shape ({}, {}) does not match ({dim1}, {dim2})",
                obs.dim1, obs.dim2
            )));
        }
        let expected = dim1
            .checked_mul(dim2)
            .ok_or_else(|| DistortionError::InvalidInput("image dimensions overflow".into()))?;
        if obs.image.len() != expected {
            return Err(DistortionError::InvalidInput(format!(
                "observation {e} image length {} does not match {dim1}x{dim2}",
                obs.image.len()
            )));
        }
        if let Some(m) = obs.mask
            && m.len() != expected
        {
            return Err(DistortionError::InvalidInput(format!(
                "observation {e} mask length {} does not match {expected}",
                m.len()
            )));
        }
        let prep = super::image_auto::PreparedRingImage::prepare(
            obs.image,
            obs.mask,
            dim1,
            dim2,
            explicit_upper,
        )
        .ok_or_else(|| {
            DistortionError::InsufficientPoints(format!(
                "observation {e} has insufficient signal variance for ring extraction"
            ))
        })?;
        prepared.push(prep);
        cur_ponis.push(obs.poni.clone());
    }

    let n_passes = options.n_passes.clamp(1, 6);
    let n_az = options.n_azimuth.clamp(12, 360);
    let max_ring_index = options.max_ring_index.max(1);

    let mut cur_field: Option<DistortionField> = None;
    let mut last_result: Option<DistortionResult> = None;
    let mut last_points: Vec<CalibrationPoints> = Vec::new();
    let mut last_n_rings: Vec<usize> = Vec::new();
    let mut last_input_ponis: Vec<Poni> = Vec::new();
    let mut initial_rms_px = f64::NAN;
    let mut passes_done = 0usize;
    let mut ran_final_cv = false;

    for pass in 0..n_passes {
        // Progressive shrinking window: wider on pass 0 to catch distorted
        // outer rings before any correction, tightening on later passes once
        // ring trajectories follow the fitted distortion field.
        let hw = options.search_half_width_px.unwrap_or(match pass {
            0 => 8,
            1 => 6,
            _ => 4,
        });
        let tangent_half = if pass == 0 { 2 } else { 3 };

        let mut pass_pts = Vec::with_capacity(observations.len());
        let mut pass_n_rings = Vec::with_capacity(observations.len());
        for (e, obs) in observations.iter().enumerate() {
            let (pts, nr) = prepared[e].extract_with_distortion(
                &cur_ponis[e],
                obs.calibrant,
                hw,
                n_az,
                options.max_rings,
                max_ring_index,
                tangent_half,
                cur_field.as_ref(),
            );
            pass_pts.push(pts);
            pass_n_rings.push(nr);
        }

        // Skip expensive CV on intermediate passes; run full CV on the final pass.
        let is_final_pass = pass + 1 == n_passes;
        let mut pass_opts = options.distortion.clone();
        if !is_final_pass {
            pass_opts.cv_folds = 0;
        }
        let obs_refs: Vec<DistortionObservation<'_>> = observations
            .iter()
            .enumerate()
            .map(|(e, o)| DistortionObservation {
                points: &pass_pts[e],
                poni: &cur_ponis[e],
                calibrant: o.calibrant,
            })
            .collect();

        match estimate_distortion_multi(&obs_refs, dim1, dim2, &pass_opts) {
            Ok(res) => {
                if pass == 0 {
                    initial_rms_px = res.rms_before_px;
                }
                last_input_ponis = cur_ponis;
                cur_ponis = res.ponis.clone();
                cur_field = Some(res.field.clone());
                last_result = Some(res);
                last_points = pass_pts;
                last_n_rings = pass_n_rings;
                passes_done = pass + 1;
                ran_final_cv = is_final_pass;
            }
            Err(e) => {
                if last_result.is_some() {
                    break;
                }
                return Err(e);
            }
        }
    }

    // If a later pass failed after an earlier pass succeeded without CV,
    // re-run the last good pass with full CV options so `cv_rms_px` and
    // `significant` are never silently based on in-sample residuals.
    if !ran_final_cv && options.distortion.cv_folds >= 2 && last_result.is_some() {
        let obs_refs: Vec<DistortionObservation<'_>> = observations
            .iter()
            .enumerate()
            .map(|(e, o)| DistortionObservation {
                points: &last_points[e],
                poni: &last_input_ponis[e],
                calibrant: o.calibrant,
            })
            .collect();
        if let Ok(res_cv) = estimate_distortion_multi(&obs_refs, dim1, dim2, &options.distortion) {
            last_result = Some(res_cv);
        }
    }

    let distortion = last_result.ok_or_else(|| {
        DistortionError::InsufficientPoints("no distortion pass succeeded".into())
    })?;
    Ok(DistortionImageResult {
        distortion,
        points: last_points,
        n_rings: last_n_rings,
        initial_rms_px,
        n_passes_completed: passes_done,
    })
}

/// Estimate spatial detector distortion from calibration control points and a
/// converged [`Poni`].
pub fn estimate_distortion(
    points: &CalibrationPoints,
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    calibrant: &Calibrant,
    options: &DistortionOptions,
) -> Result<DistortionResult, DistortionError> {
    estimate_distortion_multi(
        &[DistortionObservation {
            points,
            poni,
            calibrant,
        }],
        dim1,
        dim2,
        options,
    )
}

/// Jointly estimate a single shared detector distortion field from multiple
/// calibration exposures (e.g. different detector positions, distances, tilts,
/// or wavelengths).
///
/// Each exposure retains its own [`Poni`] (re-refined independently when
/// `options.refine_poni` is `true`) while sharing one physical detector
/// distortion field `F(d1, d2)`. Multiple detector positions let rings cross
/// the same pixels at different angles, breaking tangential and rigid-PONI
/// degeneracies that are unobservable from a single exposure.
pub fn estimate_distortion_multi(
    observations: &[DistortionObservation<'_>],
    dim1: usize,
    dim2: usize,
    options: &DistortionOptions,
) -> Result<DistortionResult, DistortionError> {
    if dim1 == 0 || dim2 == 0 {
        return Err(DistortionError::InvalidInput(
            "detector dimensions must be positive".into(),
        ));
    }
    if observations.is_empty() {
        return Err(DistortionError::InsufficientPoints(
            "no calibration observations provided".into(),
        ));
    }
    if !options.huber_c_px.is_finite() || options.huber_c_px <= 0.0 {
        return Err(DistortionError::InvalidInput(
            "huber_c_px must be positive and finite".into(),
        ));
    }

    let mut cur_ponis: Vec<Poni> = Vec::with_capacity(observations.len());
    let mut active_per_obs: Vec<Vec<usize>> = Vec::with_capacity(observations.len());
    let mut total_active = 0usize;

    for (e, obs_in) in observations.iter().enumerate() {
        let p = obs_in.poni;
        if !p.distance.is_finite()
            || p.distance <= 0.0
            || !p.wavelength.is_finite()
            || p.wavelength <= 0.0
            || !p.pixel1.is_finite()
            || p.pixel1 <= 0.0
            || !p.pixel2.is_finite()
            || p.pixel2 <= 0.0
        {
            return Err(DistortionError::InvalidInput(format!(
                "observation {e} poni has non-finite or non-positive distance, wavelength, or pixel size"
            )));
        }
        cur_ponis.push(p.clone());
        let tth_rings = obs_in.calibrant.two_theta_rad(p.wavelength);
        let mut active = Vec::with_capacity(obs_in.points.len());
        for i in 0..obs_in.points.len() {
            if let Some(rk) = obs_in.points.ring[i]
                && let Some(Some(tgt)) = tth_rings.get(rk)
                && tgt.is_finite()
                && obs_in.points.d1[i].is_finite()
                && obs_in.points.d2[i].is_finite()
            {
                active.push(i);
            }
        }
        total_active += active.len();
        active_per_obs.push(active);
    }

    if total_active < 12 {
        return Err(DistortionError::InsufficientPoints(format!(
            "need at least 12 ring-assigned control points across observations, got {total_active}"
        )));
    }

    let (rms_before_rad, rms_before_px, point_residuals_before_px) =
        evaluate_residuals_multi(observations, &active_per_obs, &cur_ponis, None);

    let n_outer = if options.refine_poni { 3 } else { 1 };
    let mut field = fit_model_multi(
        observations,
        &active_per_obs,
        dim1,
        dim2,
        &cur_ponis,
        &options.model,
        options.huber_c_px,
    )?;

    for it in 0..n_outer {
        if it > 0 {
            field = fit_model_multi(
                observations,
                &active_per_obs,
                dim1,
                dim2,
                &cur_ponis,
                &options.model,
                options.huber_c_px,
            )?;
        }
        if options.refine_poni && it + 1 < n_outer {
            let mut mask = options.refine_mask;
            mask.rot3 = false;
            let cal_opts = CalibrationOptions {
                mask,
                loss: Loss::Huber { c: 0.002 },
                auto_assign_rings: false,
                assign_tolerance_rad: 0.05,
                max_iter: 40,
                tol: 1e-10,
            };
            for (e, obs_in) in observations.iter().enumerate() {
                if active_per_obs[e].len() < 6 {
                    continue;
                }
                let tc = TrigonometricConstants::new(&cur_ponis[e]);
                let mut shifted = CalibrationPoints::new();
                for &i in &active_per_obs[e] {
                    let d1 = obs_in.points.d1[i];
                    let d2 = obs_in.points.d2[i];
                    let (mut dd1, mut dd2) = field.displacement_px(d1, d2);
                    let dz = field.dz_m(d1, d2);
                    if dz.abs() > 0.0 {
                        let (g1, g2, gz) = tth_sensitivities(&cur_ponis[e], &tc, d1, d2);
                        let g2_norm = g1 * g1 + g2 * g2;
                        if g2_norm.is_finite() && g2_norm > 1e-24 {
                            // Equivalent radial shift for out-of-plane dz so BowZ
                            // and 3D PerModule also couple cleanly with PONI refine.
                            let scale = (gz * dz) / g2_norm;
                            dd1 += scale * g1;
                            dd2 += scale * g2;
                        }
                    }
                    shifted.push(d1 + dd1, d2 + dd2, obs_in.points.ring[i]);
                }
                let geom = Geometry::new(dim1, dim2, cur_ponis[e].clone());
                if let Ok(res) = refine(&geom, &shifted, obs_in.calibrant, &cal_opts)
                    && res.poni.distance.is_finite()
                    && res.poni.distance > 1e-3
                {
                    cur_ponis[e] = res.poni;
                }
            }
        }
    }

    let (rms_after_rad, rms_after_px, point_residuals_after_px) =
        evaluate_residuals_multi(observations, &active_per_obs, &cur_ponis, Some(&field));

    let mut max_displacement_px = 0.0_f64;
    for (e, obs_in) in observations.iter().enumerate() {
        for &i in &active_per_obs[e] {
            let (dd1, dd2) = field.displacement_px(obs_in.points.d1[i], obs_in.points.d2[i]);
            max_displacement_px = max_displacement_px.max(dd1.hypot(dd2));
        }
    }

    // K-fold cross-validation stratified across all observations, reusing
    // precomputed sensitivities and running folds in parallel via Rayon.
    let (cv_rms_px, cv_ran) = if options.cv_folds >= 2 && total_active >= options.cv_folds * 6 {
        let k_folds = options.cv_folds;
        let all_obs = build_observations_multi(observations, &active_per_obs, &cur_ponis);
        let (sq_sum, n_cv): (f64, usize) = (0..k_folds)
            .into_par_iter()
            .map(|fold| {
                let mut train_obs = Vec::with_capacity(all_obs.len());
                let mut test_per_obs: Vec<Vec<usize>> = vec![Vec::new(); observations.len()];
                let mut test_total = 0usize;
                for (pos, &o) in all_obs.iter().enumerate() {
                    if pos % k_folds == fold {
                        test_per_obs[o.obs_idx].push(o.pt_idx);
                        test_total += 1;
                    } else {
                        train_obs.push(o);
                    }
                }
                if test_total == 0 {
                    return (0.0, 0);
                }
                match fit_from_obs(
                    &train_obs,
                    dim1,
                    dim2,
                    &cur_ponis[0],
                    &options.model,
                    options.huber_c_px,
                ) {
                    Ok(fold_field) => {
                        let (_, fold_rms_px, _) = evaluate_residuals_multi(
                            observations,
                            &test_per_obs,
                            &cur_ponis,
                            Some(&fold_field),
                        );
                        (fold_rms_px * fold_rms_px * (test_total as f64), test_total)
                    }
                    Err(_) => (0.0, 0),
                }
            })
            .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if n_cv > 0 {
            ((sq_sum / n_cv as f64).sqrt(), true)
        } else {
            (rms_after_px, false)
        }
    } else {
        (rms_after_px, false)
    };

    // Only mark significant when out-of-sample CV actually ran and improved RMS.
    let significant = cv_ran && cv_rms_px < 0.95 * rms_before_px && rms_after_px < rms_before_px;
    let module_offsets = match &field {
        DistortionField::PerModule { offsets, .. } => offsets.clone(),
        _ => Vec::new(),
    };
    let primary_poni = cur_ponis[0].clone();

    Ok(DistortionResult {
        poni: primary_poni,
        ponis: cur_ponis,
        model: options.model.clone(),
        field,
        rms_before_rad,
        rms_after_rad,
        rms_before_px,
        rms_after_px,
        cv_rms_px,
        significant,
        max_displacement_px,
        n_points_used: total_active,
        point_residuals_before_px,
        point_residuals_after_px,
        module_offsets,
    })
}

// ---------- Geometry & residual helpers ----------

#[inline]
fn eval_tth_at(poni: &Poni, tc: &TrigonometricConstants, d1: f64, d2: f64, dz: f64) -> f64 {
    let p1 = (d1 + 0.5) * poni.pixel1 - poni.poni1;
    let p2 = (d2 + 0.5) * poni.pixel2 - poni.poni2;
    let p3 = poni.distance + dz;
    let x1 = f_x1(&p1, &p2, &p3, tc);
    let x2 = f_x2(&p1, &p2, &p3, tc);
    let x3 = f_x3(&p1, &p2, &p3, tc);
    f_tth(&x1, &x2, &x3)
}

#[inline]
fn tth_sensitivities(
    poni: &Poni,
    tc: &TrigonometricConstants,
    d1: f64,
    d2: f64,
) -> (f64, f64, f64) {
    let hd = 1e-4;
    let hz = 1e-6;
    let g1 = (eval_tth_at(poni, tc, d1 + hd, d2, 0.0) - eval_tth_at(poni, tc, d1 - hd, d2, 0.0))
        / (2.0 * hd);
    let g2 = (eval_tth_at(poni, tc, d1, d2 + hd, 0.0) - eval_tth_at(poni, tc, d1, d2 - hd, 0.0))
        / (2.0 * hd);
    let gz = (eval_tth_at(poni, tc, d1, d2, hz) - eval_tth_at(poni, tc, d1, d2, -hz)) / (2.0 * hz);
    (g1, g2, gz)
}

fn evaluate_residuals_multi(
    observations: &[DistortionObservation<'_>],
    active_per_obs: &[Vec<usize>],
    ponis: &[Poni],
    field: Option<&DistortionField>,
) -> (f64, f64, Vec<f64>) {
    let total_len: usize = observations.iter().map(|o| o.points.len()).sum();
    let mut per_point_px = Vec::with_capacity(total_len);
    let mut sum_rad2 = 0.0;
    let mut sum_px2 = 0.0;
    let mut n_tot = 0usize;

    for (e, obs_in) in observations.iter().enumerate() {
        let poni = &ponis[e];
        let tc = TrigonometricConstants::new(poni);
        let tth_rings = obs_in.calibrant.two_theta_rad(poni.wavelength);
        let base_off = per_point_px.len();
        per_point_px.resize(base_off + obs_in.points.len(), 0.0);
        for &i in &active_per_obs[e] {
            let d1 = obs_in.points.d1[i];
            let d2 = obs_in.points.d2[i];
            let Some(Some(tgt)) = obs_in.points.ring[i].and_then(|rk| tth_rings.get(rk)) else {
                continue;
            };
            let (dd1, dd2, dz) = match field {
                Some(f) => {
                    let (a, b) = f.displacement_px(d1, d2);
                    (a, b, f.dz_m(d1, d2))
                }
                None => (0.0, 0.0, 0.0),
            };
            let pred = eval_tth_at(poni, &tc, d1 + dd1, d2 + dd2, dz);
            let dr_rad = tgt - pred;
            let (g1, g2, _) = tth_sensitivities(poni, &tc, d1, d2);
            let g_norm = g1.hypot(g2).max(1e-12);
            let dr_px = dr_rad / g_norm;
            per_point_px[base_off + i] = dr_px;
            sum_rad2 += dr_rad * dr_rad;
            sum_px2 += dr_px * dr_px;
            n_tot += 1;
        }
    }
    let n = n_tot.max(1) as f64;
    ((sum_rad2 / n).sqrt(), (sum_px2 / n).sqrt(), per_point_px)
}

#[derive(Clone, Copy)]
struct ObsPoint {
    obs_idx: usize,
    pt_idx: usize,
    d1: f64,
    d2: f64,
    /// Unit radial sensitivity `(g1/|g|, g2/|g|)` in pixels⁻¹.
    u1: f64,
    u2: f64,
    /// Out-of-plane sensitivity `gz / |g|` (pixels per metre of `δz`).
    uz: f64,
    /// Target radial shift `(2θ_target − 2θ_0) / |g|` in pixels.
    rhs_px: f64,
}

fn build_observations_multi(
    observations: &[DistortionObservation<'_>],
    active_per_obs: &[Vec<usize>],
    ponis: &[Poni],
) -> Vec<ObsPoint> {
    let cap: usize = active_per_obs.iter().map(Vec::len).sum();
    let mut obs = Vec::with_capacity(cap);
    for (e, obs_in) in observations.iter().enumerate() {
        let poni = &ponis[e];
        let tc = TrigonometricConstants::new(poni);
        let tth_rings = obs_in.calibrant.two_theta_rad(poni.wavelength);
        for &i in &active_per_obs[e] {
            let d1 = obs_in.points.d1[i];
            let d2 = obs_in.points.d2[i];
            let Some(Some(tgt)) = obs_in.points.ring[i].and_then(|rk| tth_rings.get(rk)) else {
                continue;
            };
            let pred = eval_tth_at(poni, &tc, d1, d2, 0.0);
            let (g1, g2, gz) = tth_sensitivities(poni, &tc, d1, d2);
            let g_norm = g1.hypot(g2);
            if !g_norm.is_finite() || !gz.is_finite() || !pred.is_finite() || g_norm < 1e-12 {
                continue;
            }
            obs.push(ObsPoint {
                obs_idx: e,
                pt_idx: i,
                d1,
                d2,
                u1: g1 / g_norm,
                u2: g2 / g_norm,
                uz: gz / g_norm,
                rhs_px: (tgt - pred) / g_norm,
            });
        }
    }
    obs
}
