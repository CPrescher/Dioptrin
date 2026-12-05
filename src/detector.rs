//! Physical detector coordinates, independent of image decoding.
//!
//! Coordinates are grid-boundary coordinates (pixel centres are i + 0.5),
//! positions are [z, slow, fast] in metres. Orientations follow pyFAI 0..4.
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};
pub mod spline;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum PixelMap {
    #[default]
    Uniform,
    /// Independent lower/upper edges allow module gaps and curved surfaces.
    Separable {
        slow: Vec<[[f64; 3]; 2]>,
        fast: Vec<[[f64; 3]; 2]>,
    },
    /// NeXus pixel corners, ordered A(low,low), B(high,low), C, D.
    Corners {
        shape: [usize; 2],
        values: Arc<Vec<[[f64; 3]; 4]>>,
    },
    Transformed {
        base: Arc<Detector>,
        operation: DetectorTransform,
    },
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum DetectorTransform {
    #[default]
    Identity,
    Half,
    Transpose,
    Transverse,
    Left,
    Right,
    Horizontal,
    Vertical,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detector {
    pub name: String,
    pub aliases: Vec<String>,
    /// Factory options represented by this frozen physical mapping.
    #[serde(default)]
    pub config: serde_json::Value,
    pub pixel1: f64,
    pub pixel2: f64,
    /// Manufacturer-specific binning pitches (not always exact multiples).
    #[serde(default)]
    pub binning_pitches: Vec<(usize, f64)>,
    pub max_shape: Option<[usize; 2]>,
    pub orientation: u8,
    pub map: PixelMap,
    /// Half-open flattened intervals in the unbinned detector grid.
    pub mask: Vec<[usize; 2]>,
    /// pyFAI's circular mask (MAR 345, Rayonix), evaluated on each binned
    /// image; replaces `mask` when set.
    #[serde(default)]
    pub circular_mask: bool,
    /// Image operation applied since the circle was defined, recorded by
    /// `transformed` for a uniform map with `circular_mask` (a `Transformed`
    /// map evaluates the circle through its base, and this stays Identity).
    #[serde(default, skip_serializing_if = "is_identity")]
    pub circular_mask_transform: DetectorTransform,
    pub spline: Option<Arc<spline::Spline>>,
    /// Unsupported catalog models are never approximated as uniform pixels.
    pub unsupported: Option<String>,
}
impl Detector {
    pub fn is_contiguous(&self) -> bool {
        match &self.map {
            PixelMap::Uniform => true,
            PixelMap::Separable { slow, fast } => slow
                .windows(2)
                .chain(fast.windows(2))
                .all(|w| (0..3).all(|k| (w[0][1][k] - w[1][0][k]).abs() < 1e-14)),
            _ => false,
        }
    }
    pub fn custom(pixel1: f64, pixel2: f64) -> Self {
        Self {
            name: "Detector".into(),
            aliases: vec![],
            config: serde_json::Value::Null,
            pixel1,
            pixel2,
            binning_pitches: vec![],
            max_shape: None,
            orientation: 3,
            map: PixelMap::Uniform,
            mask: vec![],
            circular_mask: false,
            circular_mask_transform: DetectorTransform::Identity,
            spline: None,
            unsupported: None,
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if !self.pixel1.is_finite()
            || self.pixel1 <= 0.
            || !self.pixel2.is_finite()
            || self.pixel2 <= 0.
        {
            return Err("Detector pixel sizes must be positive and finite.".into());
        }
        if self
            .binning_pitches
            .iter()
            .any(|(b, p)| *b == 0 || !p.is_finite() || *p <= 0.)
        {
            return Err("Invalid detector binning pitches.".into());
        }
        if self.orientation > 4 {
            return Err("Detector orientations 5–8 are not supported by pyFAI's physical detector model or this importer.".into());
        }
        if let Some(reason) = &self.unsupported {
            return Err(reason.clone());
        }
        if self
            .max_shape
            .is_some_and(|s| s.contains(&0) || s[0].checked_mul(s[1]).is_none())
        {
            return Err("Invalid detector shape.".into());
        }
        match &self.map {
            PixelMap::Separable { slow, fast } => {
                if Some([slow.len(), fast.len()]) != self.max_shape
                    || slow
                        .iter()
                        .chain(fast)
                        .flatten()
                        .flatten()
                        .any(|v| !v.is_finite())
                {
                    return Err("Invalid separable detector map.".into());
                }
            }
            PixelMap::Corners { shape, values } => {
                if Some(*shape) != self.max_shape
                    || shape[0].checked_mul(shape[1]) != Some(values.len())
                    || values.iter().flatten().flatten().any(|v| !v.is_finite())
                {
                    return Err("Invalid detector pixel corners.".into());
                }
            }
            PixelMap::Transformed { base, .. } => {
                if self.circular_mask_transform != DetectorTransform::Identity {
                    return Err(
                        "A transformed detector map takes its circular mask from its base.".into(),
                    );
                }
                base.validate()?
            }
            _ => {}
        }
        if let Some(s) = &self.spline {
            s.validate()?;
        }
        // `transformed` keeps the base's fixed shape, with the axes swapped by a
        // rotation or transposition; without it any image shape would pass.
        if let PixelMap::Transformed { base, operation } = &self.map
            && self.max_shape
                != base.max_shape.map(|[h, w]| {
                    if swaps_axes(*operation) {
                        [w, h]
                    } else {
                        [h, w]
                    }
                })
        {
            return Err("A transformed detector map must keep its base's shape.".into());
        }
        if self
            .mask
            .iter()
            .any(|[a, b]| a >= b || self.max_shape.is_none_or(|s| *b > s[0] * s[1]))
        {
            return Err("Invalid detector mask intervals.".into());
        }
        Ok(())
    }
    /// Integer binning only. Never guess crops or silently reshape masks.
    pub fn binning(&self, shape: [usize; 2]) -> Result<[usize; 2], String> {
        if shape.contains(&0) || self.max_shape.is_some_and(|s| s.contains(&0)) {
            return Err("Invalid detector shape.".into());
        }
        if let Some(reason) = &self.unsupported {
            return Err(reason.clone());
        }
        let Some(max) = self.max_shape else {
            return Ok([1, 1]);
        };
        if shape.contains(&0) || max[0] % shape[0] != 0 || max[1] % shape[1] != 0 {
            return Err(format!(
                "Detector {} has shape {max:?}; image {shape:?} is not an integer binning. Select Custom for a cropped image.",
                self.name
            ));
        }
        let bin = [max[0] / shape[0], max[1] / shape[1]];
        if !self.binning_pitches.is_empty()
            && bin
                .iter()
                .any(|b| !self.binning_pitches.iter().any(|(k, _)| k == b))
        {
            return Err("Detector binning has no manufacturer pixel-pitch definition.".into());
        }
        Ok(bin)
    }
    pub fn effective_pixels(&self, shape: [usize; 2]) -> [f64; 2] {
        let bin = self
            .max_shape
            .map(|s| [s[0] / shape[0], s[1] / shape[1]])
            .unwrap_or([1, 1]);
        let pitch = |b: usize, p: f64| {
            self.binning_pitches
                .iter()
                .find(|(k, _)| *k == b)
                .map(|(_, p)| *p)
                .unwrap_or(p * b as f64)
        };
        [pitch(bin[0], self.pixel1), pitch(bin[1], self.pixel2)]
    }
    fn oriented(&self, shape: [usize; 2], row: f64, col: f64) -> (f64, f64) {
        (
            if matches!(self.orientation, 1 | 2) {
                shape[0] as f64 - row
            } else {
                row
            },
            if matches!(self.orientation, 1 | 4) {
                shape[1] as f64 - col
            } else {
                col
            },
        )
    }
    pub fn position(&self, shape: [usize; 2], row: f64, col: f64) -> [f64; 3] {
        let logical = [row, col];
        let (mut row, mut col) = self.oriented(shape, row, col);
        if let PixelMap::Transformed { base, operation } = &self.map {
            // Map the point into the base image of the same binning, mirroring
            // or rotating the offset inside the pixel with it (so pixel edges
            // and corner-grid nodes land on the right edges), and let the base
            // apply its own binning: a binned pixel that spans base pixels, a
            // module gap or a curved surface then has the base's binned
            // quadrilateral, consistent with `corners` and `builtin_mask`.
            let r = (row.floor().max(0.) as usize).min(shape[0] - 1);
            let c = (col.floor().max(0.) as usize).min(shape[1] - 1);
            let (original, rr, cc) = inverse_pixel(*operation, shape, r, c);
            let (fr, fc) = inverse_offset(*operation, row - r as f64, col - c as f64);
            return base.position(original, rr as f64 + fr, cc as f64 + fc);
        }
        let bin = self
            .max_shape
            .map(|s| [s[0] / shape[0], s[1] / shape[1]])
            .unwrap_or([1, 1]);
        if bin != [1, 1] && !matches!(self.map, PixelMap::Uniform) && self.spline.is_none() {
            // corners handles orientation itself.
            let (unoriented_r, unoriented_c) = (logical[0], logical[1]);
            let ur = (unoriented_r.floor().max(0.) as usize).min(shape[0] - 1);
            let uc = (unoriented_c.floor().max(0.) as usize).min(shape[1] - 1);
            return interpolate(
                &self.corners(shape, ur, uc),
                unoriented_r - ur as f64,
                unoriented_c - uc as f64,
            );
        }
        row *= bin[0] as f64;
        col *= bin[1] as f64;
        if let Some(s) = &self.spline {
            let (dx, dy) = s.displacement(col, row);
            return [0., (row + dy) * self.pixel1, (col + dx) * self.pixel2];
        }
        match &self.map {
            PixelMap::Uniform => {
                let p = self.effective_pixels(shape);
                [0., row / bin[0] as f64 * p[0], col / bin[1] as f64 * p[1]]
            }
            PixelMap::Separable { slow, fast } => {
                let a = edge(slow, row);
                let b = edge(fast, col);
                std::array::from_fn(|k| a[k] + b[k])
            }
            PixelMap::Corners { shape, values } => {
                let r = (row.floor().max(0.) as usize).min(shape[0] - 1);
                let c = (col.floor().max(0.) as usize).min(shape[1] - 1);
                interpolate(&values[r * shape[1] + c], row - r as f64, col - c as f64)
            }
            PixelMap::Transformed { .. } => unreachable!("handled above"),
        }
    }
    /// Physical quadrilateral of one logical pixel, retaining both sides of gaps.
    pub fn corners(&self, shape: [usize; 2], row: usize, col: usize) -> [[f64; 3]; 4] {
        // Evaluate just inside the pixel to choose its own edge at discontinuities.
        let (r, c) = self.oriented(shape, row as f64 + 0.5, col as f64 + 0.5);
        if let PixelMap::Transformed { base, operation } = &self.map {
            let (original, r, c) =
                inverse_pixel(*operation, shape, r.floor() as usize, c.floor() as usize);
            return base.corners(original, r, c);
        }
        let bin = self
            .max_shape
            .map(|s| [s[0] / shape[0], s[1] / shape[1]])
            .unwrap_or([1, 1]);
        let rr = (r.floor() as usize) * bin[0];
        let cc = (c.floor() as usize) * bin[1];
        let sample = |r: usize, c: usize, dr: f64, dc: f64| match &self.map {
            PixelMap::Separable { slow, fast } => std::array::from_fn(|k| {
                slow[r][usize::from(dr > 0.)][k] + fast[c][usize::from(dc > 0.)][k]
            }),
            PixelMap::Corners { shape, values } => interpolate(&values[r * shape[1] + c], dr, dc),
            _ => self.position(shape, row as f64 + dr, col as f64 + dc),
        };
        if matches!(self.map, PixelMap::Uniform) || self.spline.is_some() {
            return [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
                .map(|[a, b]| self.position(shape, row as f64 + a, col as f64 + b));
        }
        let lowr = rr;
        let highr = rr + bin[0] - 1;
        let lowc = cc;
        let highc = cc + bin[1] - 1;
        let mut v = [
            sample(lowr, lowc, 0., 0.),
            sample(highr, lowc, 1., 0.),
            sample(highr, highc, 1., 1.),
            sample(lowr, highc, 0., 1.),
        ];
        if matches!(self.orientation, 1 | 2) {
            v.swap(0, 1);
            v.swap(3, 2);
        }
        if matches!(self.orientation, 1 | 4) {
            v.swap(0, 3);
            v.swap(1, 2);
        }
        v
    }
    pub fn builtin_mask(&self, shape: [usize; 2]) -> Result<Vec<u8>, String> {
        self.validate()?;
        let bin = self.binning(shape)?;
        if !self.circular_mask {
            return Ok(self.interval_mask(shape, bin));
        }
        // pyFAI `calc_mask` of the circular detectors, drawn on the image the
        // base detector is evaluated on: integer-division centre and radius
        // at the binned shape. That circle is not symmetric under flips of
        // odd shapes, so a transformed detector maps each pixel back to the
        // base image of the same binning instead of drawing its own circle.
        // Unlike pyFAI's, the circle follows the detector orientation (as the
        // mask intervals do); catalogue detectors have orientation 3.
        // The circle of the base image, written in this image's own pixel
        // coordinates: a flip moves the centre c of an axis of length n to
        // n − c (coordinates are half-integers, so this is exact), and an
        // axis swap exchanges the centres. The radius stays the base's.
        use DetectorTransform::*;
        let frame = self.circle_frame();
        let [h, w] = shape;
        let base = inverse_pixel(frame, shape, 0, 0).0;
        let (cy, cx) = ((base[0] / 2) as f64, (base[1] / 2) as f64);
        let (h_f, w_f) = (h as f64, w as f64);
        let (row_centre, col_centre) = match frame {
            Identity => (cy, cx),
            Half => (h_f - cy, w_f - cx),
            Horizontal => (cy, w_f - cx),
            Vertical => (h_f - cy, cx),
            Transpose => (cx, cy),
            Transverse => (h_f - cx, w_f - cy),
            Left => (h_f - cx, cy),
            Right => (cx, w_f - cy),
        };
        let mut mask = vec![0; h * w];
        for (r, row) in mask.chunks_exact_mut(w).enumerate() {
            let dr2 = (r as f64 + 0.5 - row_centre).powi(2);
            for (c, v) in row.iter_mut().enumerate() {
                *v = u8::from(dr2 + (c as f64 + 0.5 - col_centre).powi(2) > cy.powi(2));
            }
        }
        Ok(mask)
    }
    /// Total dihedral transform from this detector's logical image grid to the
    /// underlying unoriented base pixel grid used by [`Self::position`].
    pub(crate) fn position_transform(&self) -> DetectorTransform {
        match &self.map {
            PixelMap::Transformed { base, operation } => compose(
                base.position_transform(),
                compose(*operation, orientation_flip(self.orientation)),
            ),
            _ => orientation_flip(self.orientation),
        }
    }
    /// Physical pixel pitches `[slow, fast]` (metres) along `position()[1]` and
    /// `position()[2]` for an image of logical `shape`, unwinding any
    /// `PixelMap::Transformed` axis swaps so binning is evaluated on the base
    /// detector's own axes.
    pub(crate) fn base_effective_pixels(&self, shape: [usize; 2]) -> [f64; 2] {
        match &self.map {
            PixelMap::Transformed { base, operation } => {
                let base_shape = if swaps_axes(*operation) {
                    [shape[1], shape[0]]
                } else {
                    shape
                };
                base.base_effective_pixels(base_shape)
            }
            _ => self.effective_pixels(shape),
        }
    }
    /// The pixel permutation from this detector's image to the unoriented
    /// image of the detector that defines the circle: per level, the
    /// orientation flip, then the transform (`Transformed` maps), or the
    /// recorded `circular_mask_transform`, then the orientation flip
    /// (uniform maps).
    fn circle_frame(&self) -> DetectorTransform {
        // `compose(b, a)`: the inverse of `a`, then of `b`, on pixels.
        match &self.map {
            PixelMap::Transformed { base, operation } => compose(
                base.circle_frame(),
                compose(*operation, orientation_flip(self.orientation)),
            ),
            _ => compose(
                orientation_flip(self.orientation),
                self.circular_mask_transform,
            ),
        }
    }
    /// Explicit full-resolution intervals reduced to the binned image (a
    /// binned pixel is masked if any of its pixels is).
    fn interval_mask(&self, shape: [usize; 2], bin: [usize; 2]) -> Vec<u8> {
        let mut mask = vec![0; shape[0] * shape[1]];
        let Some(max) = self.max_shape else {
            return mask;
        };
        for [start, end] in &self.mask {
            for i in *start..*end {
                let mut r = (i / max[1]) / bin[0];
                let mut c = (i % max[1]) / bin[1];
                if matches!(self.orientation, 1 | 2) {
                    r = shape[0] - 1 - r;
                }
                if matches!(self.orientation, 1 | 4) {
                    c = shape[1] - 1 - c;
                }
                mask[r * shape[1] + c] = 1;
            }
        }
        mask
    }
    /// Full-resolution intervals that make `interval_mask` mask the pixels
    /// (row, column) of this detector's image for which `masked` holds.
    fn intervals(
        &self,
        shape: [usize; 2],
        masked: impl Fn(usize, usize) -> bool,
    ) -> Vec<[usize; 2]> {
        let mut start = None;
        let mut intervals = vec![];
        for i in 0..=shape[0] * shape[1] {
            let value = i < shape[0] * shape[1] && {
                let (r, c) = self.oriented(
                    shape,
                    (i / shape[1]) as f64 + 0.5,
                    (i % shape[1]) as f64 + 0.5,
                );
                masked(r.floor() as usize, c.floor() as usize)
            };
            if value {
                start.get_or_insert(i);
            } else if let Some(a) = start.take() {
                intervals.push([a, i]);
            }
        }
        intervals
    }
    pub fn has_spline(&self) -> bool {
        self.spline.is_some()
            || matches!(&self.map,PixelMap::Transformed{base,..} if base.has_spline())
    }
    pub fn clear_spline(&mut self) {
        self.spline = None;
        if let PixelMap::Transformed { base, operation } = &mut self.map {
            Arc::make_mut(base).clear_spline();
            if matches!(base.map, PixelMap::Uniform) {
                // Become what `transformed` gives a uniform base: a uniform
                // map in the base orientation (which positions, corners and
                // the circle need), with the operation recorded for the
                // circle. All other fields are the user's and stay; the
                // intervals are re-encoded for the new orientation so they
                // mask the same pixels of this image.
                let operation = *operation;
                let (orientation, frame) = (base.orientation, base.circular_mask_transform);
                let logical = self.max_shape.map(|s| (s, self.interval_mask(s, [1, 1])));
                self.map = PixelMap::Uniform;
                self.orientation = orientation;
                self.circular_mask_transform = if self.circular_mask {
                    compose(frame, operation)
                } else {
                    DetectorTransform::Identity
                };
                if let Some((shape, logical)) = logical {
                    self.mask = self.intervals(shape, |r, c| logical[r * shape[1] + c] != 0);
                }
            }
        }
    }
    pub fn is_flat(&self) -> bool {
        match &self.map {
            PixelMap::Uniform => true,
            PixelMap::Separable { slow, fast } => {
                slow.iter().chain(fast).flatten().all(|p| p[0] == 0.)
            }
            PixelMap::Corners { values, .. } => values.iter().flatten().all(|p| p[0] == 0.),
            PixelMap::Transformed { base, .. } => base.is_flat(),
        }
    }
    pub fn spline_area(&self, shape: [usize; 2], row: f64, col: f64) -> f64 {
        if let PixelMap::Transformed { base, operation } = &self.map {
            let (fr, fc) = (row.floor(), col.floor());
            let (original, r, c) = inverse_pixel(*operation, shape, fr as usize, fc as usize);
            // Mirror the offset with the pixel, as in `position`. The only
            // caller (`Geometry::calc_solid_angle`) passes pixel centres, where
            // this mapping is the identity.
            let (dr, dc) = inverse_offset(*operation, row - fr, col - fc);
            return base.spline_area(original, r as f64 + dr, c as f64 + dc);
        }
        let Some(s) = &self.spline else { return 1. };
        // pyFAI evaluates the spline-area finite differences in image-index
        // order, independently of the orientation used for physical positions.
        let (r, c) = (row, col);
        let bin = self
            .max_shape
            .map(|m| [m[0] / shape[0], m[1] / shape[1]])
            .unwrap_or([1, 1]);
        let (br, bc) = (bin[0] as f64, bin[1] as f64);
        let (r, c) = (r * br, c * bc);
        (1. + (s.x.evaluate(c + bc * 0.5, r) - s.x.evaluate(c - bc * 0.5, r)) / bc)
            * (1. + (s.y.evaluate(c, r + br * 0.5) - s.y.evaluate(c, r - br * 0.5)) / br)
    }
    /// Match Dioptas' image transformations: permute cached physical pixels;
    /// regular uniform detectors retain their pitch-based geometry convention.
    pub fn transformed(&self, operation: DetectorTransform) -> Result<Self, String> {
        self.validate()?;
        if operation == DetectorTransform::Identity {
            return Ok(self.clone());
        }
        let mut result = self.clone();
        // A uniform map keeps its own pixels, so it records the operation
        // for the circle; a transformed map reaches the circle through `base`.
        if self.circular_mask {
            result.circular_mask_transform = compose(self.circular_mask_transform, operation);
        }
        if !matches!(self.map, PixelMap::Uniform) || self.spline.is_some() {
            let (base, combined) = match &self.map {
                PixelMap::Transformed {
                    base,
                    operation: previous,
                } => (base.clone(), compose(*previous, operation)),
                _ => (Arc::new(self.clone()), operation),
            };
            if combined == DetectorTransform::Identity {
                result.map = base.map.clone();
                result.spline = base.spline.clone();
                result.orientation = base.orientation;
                result.circular_mask_transform = base.circular_mask_transform;
            } else {
                result.map = PixelMap::Transformed {
                    base,
                    operation: combined,
                };
                result.spline = None;
                result.orientation = 3;
                result.circular_mask_transform = DetectorTransform::Identity;
            }
        }
        if let Some(mut shape) = self.max_shape {
            // Only the explicit intervals are baked; the circle stays a rule
            // evaluated at each binning (see `builtin_mask`).
            let old = self.interval_mask(shape, [1, 1]);
            if swaps_axes(operation) {
                shape.swap(0, 1);
            }
            result.mask = result.intervals(shape, |r, c| {
                let (s, r, c) = inverse_pixel(operation, shape, r, c);
                old[r * s[1] + c] != 0
            });
            result.max_shape = Some(shape);
        }
        if swaps_axes(operation) {
            std::mem::swap(&mut result.pixel1, &mut result.pixel2);
        }
        Ok(result)
    }
}
fn inverse_pixel(
    op: DetectorTransform,
    shape: [usize; 2],
    r: usize,
    c: usize,
) -> ([usize; 2], usize, usize) {
    let [h, w] = shape;
    match op {
        DetectorTransform::Identity => (shape, r, c),
        DetectorTransform::Half => (shape, h - 1 - r, w - 1 - c),
        DetectorTransform::Transpose => ([w, h], c, r),
        DetectorTransform::Transverse => ([w, h], w - 1 - c, h - 1 - r),
        DetectorTransform::Left => ([w, h], c, h - 1 - r),
        DetectorTransform::Right => ([w, h], w - 1 - c, r),
        DetectorTransform::Horizontal => (shape, r, w - 1 - c),
        DetectorTransform::Vertical => (shape, h - 1 - r, c),
    }
}
/// Offset inside the base pixel of an offset (fr, fc) inside the logical pixel
/// that `inverse_pixel` maps onto it.
fn inverse_offset(op: DetectorTransform, fr: f64, fc: f64) -> (f64, f64) {
    match op {
        DetectorTransform::Identity => (fr, fc),
        DetectorTransform::Half => (1. - fr, 1. - fc),
        DetectorTransform::Transpose => (fc, fr),
        DetectorTransform::Transverse => (1. - fc, 1. - fr),
        DetectorTransform::Left => (fc, 1. - fr),
        DetectorTransform::Right => (1. - fc, fr),
        DetectorTransform::Horizontal => (fr, 1. - fc),
        DetectorTransform::Vertical => (1. - fr, fc),
    }
}
/// Map continuous logical grid-boundary coordinates `(row, col)` (where pixel
/// center `(d1, d2)` sits at `(d1 + 0.5, d2 + 0.5)`) on logical `shape = [h, w]`
/// to the underlying unoriented base grid `(base_shape, rb, cb)`.
pub(crate) fn inverse_grid_point(
    op: DetectorTransform,
    shape: [usize; 2],
    row: f64,
    col: f64,
) -> ([usize; 2], f64, f64) {
    let [h, w] = shape;
    let (hf, wf) = (h as f64, w as f64);
    match op {
        DetectorTransform::Identity => (shape, row, col),
        DetectorTransform::Half => (shape, hf - row, wf - col),
        DetectorTransform::Transpose => ([w, h], col, row),
        DetectorTransform::Transverse => ([w, h], wf - col, hf - row),
        DetectorTransform::Left => ([w, h], col, hf - row),
        DetectorTransform::Right => ([w, h], wf - col, row),
        DetectorTransform::Horizontal => (shape, row, wf - col),
        DetectorTransform::Vertical => (shape, hf - row, col),
    }
}
/// Exact inverse of [`inverse_grid_point`]: map base grid-boundary coordinates
/// `(rb, cb)` back to logical grid-boundary coordinates `(row, col)` on logical
/// `shape = [h, w]`.
pub(crate) fn forward_grid_point(
    op: DetectorTransform,
    shape: [usize; 2],
    rb: f64,
    cb: f64,
) -> (f64, f64) {
    let (hf, wf) = (shape[0] as f64, shape[1] as f64);
    match op {
        DetectorTransform::Identity => (rb, cb),
        DetectorTransform::Half => (hf - rb, wf - cb),
        DetectorTransform::Transpose => (cb, rb),
        DetectorTransform::Transverse => (hf - cb, wf - rb),
        DetectorTransform::Left => (hf - cb, rb),
        DetectorTransform::Right => (cb, wf - rb),
        DetectorTransform::Horizontal => (rb, wf - cb),
        DetectorTransform::Vertical => (hf - rb, cb),
    }
}
/// Linear differential of [`forward_grid_point`]: map a displacement `(dr_b, dc_b)`
/// in base grid units into logical image grid units `(dr, dc)`.
pub(crate) fn forward_delta(op: DetectorTransform, dr_b: f64, dc_b: f64) -> (f64, f64) {
    match op {
        DetectorTransform::Identity => (dr_b, dc_b),
        DetectorTransform::Half => (-dr_b, -dc_b),
        DetectorTransform::Transpose => (dc_b, dr_b),
        DetectorTransform::Transverse => (-dc_b, -dr_b),
        DetectorTransform::Left => (-dc_b, dr_b),
        DetectorTransform::Right => (dc_b, -dr_b),
        DetectorTransform::Horizontal => (dr_b, -dc_b),
        DetectorTransform::Vertical => (-dr_b, dc_b),
    }
}
/// Linear differential of [`inverse_grid_point`]: exact inverse of [`forward_delta`],
/// mapping a logical image displacement `(dr, dc)` into base grid units `(dr_b, dc_b)`.
pub(crate) fn inverse_delta(op: DetectorTransform, dr: f64, dc: f64) -> (f64, f64) {
    match op {
        DetectorTransform::Identity => (dr, dc),
        DetectorTransform::Half => (-dr, -dc),
        DetectorTransform::Transpose => (dc, dr),
        DetectorTransform::Transverse => (-dc, -dr),
        DetectorTransform::Left => (dc, -dr),
        DetectorTransform::Right => (-dc, dr),
        DetectorTransform::Horizontal => (dr, -dc),
        DetectorTransform::Vertical => (-dr, dc),
    }
}
/// `oriented` on whole pixels, as an image operation.
fn orientation_flip(orientation: u8) -> DetectorTransform {
    match orientation {
        1 => DetectorTransform::Half,
        2 => DetectorTransform::Vertical,
        4 => DetectorTransform::Horizontal,
        _ => DetectorTransform::Identity,
    }
}
fn is_identity(op: &DetectorTransform) -> bool {
    *op == DetectorTransform::Identity
}
pub(crate) fn swaps_axes(op: DetectorTransform) -> bool {
    matches!(
        op,
        DetectorTransform::Left
            | DetectorTransform::Right
            | DetectorTransform::Transpose
            | DetectorTransform::Transverse
    )
}
fn compose(before: DetectorTransform, after: DetectorTransform) -> DetectorTransform {
    use DetectorTransform::*;
    let mut middle = [3, 5];
    if swaps_axes(before) {
        middle.swap(0, 1)
    }
    let mut output = middle;
    if swaps_axes(after) {
        output.swap(0, 1)
    }
    for candidate in [
        Identity, Half, Left, Right, Horizontal, Vertical, Transpose, Transverse,
    ] {
        let same = [(0, 0), (output[0] - 1, 0), (0, output[1] - 1)]
            .iter()
            .all(|&(r, c)| {
                let (size, r1, c1) = inverse_pixel(after, output, r, c);
                let expected = inverse_pixel(before, size, r1, c1);
                inverse_pixel(candidate, output, r, c) == expected
            });
        if same {
            return candidate;
        }
    }
    unreachable!("dihedral detector permutation")
}
fn edge(values: &[[[f64; 3]; 2]], p: f64) -> [f64; 3] {
    let i = (p.floor().max(0.) as usize).min(values.len() - 1);
    let d = p - i as f64;
    std::array::from_fn(|k| values[i][0][k] * (1. - d) + values[i][1][k] * d)
}
fn interpolate(v: &[[f64; 3]; 4], r: f64, c: f64) -> [f64; 3] {
    std::array::from_fn(|k| {
        v[0][k] * (1. - r) * (1. - c)
            + v[1][k] * r * (1. - c)
            + v[2][k] * r * c
            + v[3][k] * (1. - r) * c
    })
}
pub fn catalog() -> &'static [Detector] {
    static CATALOG: OnceLock<Vec<Detector>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        use std::io::Read;
        let mut data = String::new();
        flate2::read::GzDecoder::new(&include_bytes!("detector/catalog.json.gz")[..])
            .take(32 * 1024 * 1024)
            .read_to_string(&mut data)
            .expect("bounded detector catalogue");
        serde_json::from_str(&data).expect("validated detector catalog")
    })
}
pub fn named(name: &str) -> Result<Detector, String> {
    let norm = |s: &str| s.to_lowercase().replace([' ', '_', '-'], "");
    catalog()
        .iter()
        .find(|d| norm(&d.name) == norm(name) || d.aliases.iter().any(|a| norm(a) == norm(name)))
        .cloned()
        .ok_or_else(|| format!("Unknown detector {name}."))
}

#[derive(Debug)]
pub struct Identification {
    pub selected: Option<Detector>,
    pub candidates: Vec<String>,
    pub reason: String,
}
/// Conservative first-load identification. Metadata never changes image samples.
pub fn identify(shape: [usize; 2], pixels: Option<[f64; 2]>, description: &str) -> Identification {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let text = norm(description);
    let mut identities: Vec<_> = catalog()
        .iter()
        .filter(|d| d.unsupported.is_none())
        .filter_map(|d| {
            let score = std::iter::once(&d.name)
                .chain(&d.aliases)
                .map(|s| norm(s))
                .filter(|s| s.len() >= 5 && text.contains(s))
                .map(|s| s.len())
                .max()?;
            Some((score, d))
        })
        .collect();
    let best = identities.iter().map(|(s, _)| *s).max();
    identities.retain(|(s, _)| Some(*s) == best);
    let explicit = !identities.is_empty();
    let pool: Vec<_> = if explicit {
        identities.into_iter().map(|(_, d)| d).collect()
    } else {
        catalog()
            .iter()
            .filter(|d| d.unsupported.is_none() && d.max_shape == Some(shape))
            .collect()
    };
    let valid: Vec<_> = pool
        .into_iter()
        .filter(|d| {
            d.binning(shape).is_ok_and(|_bin| {
                pixels.is_none_or(|p| {
                    d.effective_pixels(shape)
                        .iter()
                        .zip(p)
                        .all(|(a, b)| b.is_finite() && b > 0. && ((a - b) / a).abs() < 1e-4)
                })
            })
        })
        .collect();
    let candidates = valid.iter().map(|d| d.name.clone()).collect();
    let selected = if valid.len() == 1 {
        Some(valid[0].clone())
    } else {
        None
    };
    let reason = if selected.is_some() {
        if explicit {
            "Matched detector metadata"
        } else if pixels.is_some() {
            "Matched shape and pixel pitch"
        } else {
            "Unique detector shape"
        }
    } else if valid.len() > 1 {
        "Several detector definitions match; choose a detector"
    } else if explicit {
        "Detector metadata conflicts with image shape or pixel pitch; kept Custom"
    } else {
        "No unambiguous detector definition; kept Custom"
    };
    Identification {
        selected,
        candidates,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_TRANSFORMS: [DetectorTransform; 8] = [
        DetectorTransform::Identity,
        DetectorTransform::Half,
        DetectorTransform::Transpose,
        DetectorTransform::Transverse,
        DetectorTransform::Left,
        DetectorTransform::Right,
        DetectorTransform::Horizontal,
        DetectorTransform::Vertical,
    ];

    #[test]
    fn grid_point_transforms_are_exact_inverses_and_match_position() {
        let base_shape = [12usize, 20usize];
        let (p1, p2) = (7.5e-5_f64, 1.25e-4_f64);
        let slow: Vec<[[f64; 3]; 2]> = (0..base_shape[0])
            .map(|r| [[0.0, r as f64 * p1, 0.0], [0.0, (r + 1) as f64 * p1, 0.0]])
            .collect();
        let fast: Vec<[[f64; 3]; 2]> = (0..base_shape[1])
            .map(|c| [[0.0, 0.0, c as f64 * p2], [0.0, 0.0, (c + 1) as f64 * p2]])
            .collect();

        for orient in [1u8, 2, 3, 4] {
            let mut base = Detector::custom(p1, p2);
            base.max_shape = Some(base_shape);
            base.orientation = orient;
            base.map = PixelMap::Separable {
                slow: slow.clone(),
                fast: fast.clone(),
            };

            for op in ALL_TRANSFORMS {
                let det = base.transformed(op).expect("transform separable");
                let full_shape = det.max_shape.expect("transformed max_shape");
                let total_op = det.position_transform();

                // Check round-trip and differential at both unbinned and 2x2 binned shapes.
                for bin in [1usize, 2] {
                    let shape = [full_shape[0] / bin, full_shape[1] / bin];
                    let [bp1, bp2] = det.base_effective_pixels(shape);
                    assert!((bp1 - p1 * bin as f64).abs() < 1e-15);
                    assert!((bp2 - p2 * bin as f64).abs() < 1e-15);

                    for &(r, c) in &[
                        (0.0, 0.0),
                        (shape[0] as f64, shape[1] as f64),
                        (1.3, 2.7),
                        (0.5, shape[1] as f64 - 0.5),
                        (-3.2, 15.8),
                    ] {
                        let (_, rb, cb) = inverse_grid_point(total_op, shape, r, c);
                        let (r2, c2) = forward_grid_point(total_op, shape, rb, cb);
                        assert!(
                            (r2 - r).abs() < 1e-12 && (c2 - c).abs() < 1e-12,
                            "roundtrip failed for orient={orient} op={op:?}: ({r},{c}) -> ({rb},{cb}) -> ({r2},{c2})"
                        );

                        // Finite-difference check on forward_delta and inverse_delta.
                        let (dr_b, dc_b) = (0.37, -0.81);
                        let (r_p, c_p) = forward_grid_point(total_op, shape, rb + dr_b, cb + dc_b);
                        let (dr_l, dc_l) = forward_delta(total_op, dr_b, dc_b);
                        assert!(
                            ((r_p - r2) - dr_l).abs() < 1e-12 && ((c_p - c2) - dc_l).abs() < 1e-12,
                            "forward_delta mismatch for orient={orient} op={op:?}"
                        );
                        let (dr_b2, dc_b2) = inverse_delta(total_op, dr_l, dc_l);
                        assert!(
                            (dr_b2 - dr_b).abs() < 1e-12 && (dc_b2 - dc_b).abs() < 1e-12,
                            "inverse_delta roundtrip mismatch for orient={orient} op={op:?}"
                        );

                        // Inside or on the detector boundary, inverse_grid_point * base_effective_pixels must match det.position.
                        if r >= 0.0 && r <= shape[0] as f64 && c >= 0.0 && c <= shape[1] as f64 {
                            let pos = det.position(shape, r, c);
                            assert!(
                                (pos[1] - rb * bp1).abs() < 1e-12
                                    && (pos[2] - cb * bp2).abs() < 1e-12,
                                "position mismatch for orient={orient} op={op:?} bin={bin}: pos={pos:?} vs ({}, {})",
                                rb * bp1,
                                cb * bp2
                            );
                        }
                    }
                }
            }
        }
    }
}
