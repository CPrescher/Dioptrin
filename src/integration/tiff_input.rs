//! Typed TIFF adapters. Arithmetic is shared with the existing f64 CSR path.
use super::Integrator;
use crate::frame::{TiffFrame, with_decoding_result};

impl Integrator {
    pub(crate) fn integrate_tiff1d<const ERRORS: bool>(
        &self,
        frame: &TiffFrame,
        n_points: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        with_decoding_result!(&frame.pixels, |data| {
            let (r, y, e) =
                self.integrate1d_pixels_from_slice(data, frame.dim1, frame.dim2, n_points, ERRORS);
            (r, y, e.unwrap_or_default())
        })
    }

    pub(crate) fn integrate_tiff2d<const ERRORS: bool>(
        &self,
        frame: &TiffFrame,
        n_radial: usize,
        n_azimuthal: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let (h, w) = (frame.dim1, frame.dim2);
        let view = self.for_shape(h, w);
        let norm = view.normalization();
        let mask = self.checked_mask(h, w);
        let caller = if ERRORS {
            "integrate2d_with_errors"
        } else {
            "integrate2d"
        };
        let key = self.lut2d_key(&view, n_radial, n_azimuthal, caller);
        let lut = view.ensure_lut2d(key);
        with_decoding_result!(&frame.pixels, |data| {
            if self.fast_math {
                lut.integrate_pixels::<true, ERRORS, _>(data, mask, &norm)
            } else {
                lut.integrate_pixels::<false, ERRORS, _>(data, mask, &norm)
            }
        })
    }
}
