//! Cubic smoothing splines on top of `ndarray` using sparse linear algebra (`sprs`, `sprs_ldl`).
//!
//! This module provides:
//! - `NdSpline`: a compact piecewise-polynomial representation (multiple output dimensions),
//! - `CubicSmoothingSpline`: a builder that fits a cubic smoothing spline to data with optional
//!   weights, sample axis, and smoothing parameter, producing an `NdSpline` you can evaluate or differentiate.
//!
//! The implementation relies on:
//! - sparse banded operators assembled via `sprs`,
//! - an LDL^T solver from `sprs_ldl` for the small banded linear systems,
//! - `ndarray` for dense data layout, reshaping, and broadcasting.
//!
//! ### Storage layout (important)
//! For a spline of `pieces = breaks.len() - 1` and polynomial `order` (e.g. `4` for cubic),
//! coefficients are stored as a 2D array of shape `(ndim, order * pieces)`.
//! Columns are grouped by descending powers for **each piece**:
//!
//! ```text
//! [p^(order-1) | p^(order-2) | ... | p^1 | p^0]  (each block has `pieces` columns)
//! ^ block r=0       r=1                   r=order-2  r=order-1 (constants)
//! ```
//! where `p` is the local coordinate `(x - breaks[i])` within a piece `i`.
//! This layout is exploited by both evaluation (Horner-like scheme across blocks) and differentiation.

use almost::AlmostEqual;
use ndarray::{
    AsArray, CowArray, IntoDimension, NdFloat, ShapeError, Slice, concatenate, prelude::*,
};
use num_traits::{Float, MulAdd, Num};
use sprs::{CsMat, FillInReduction, Shape, SymmetryCheck, TriMat};
use sprs_ldl::Ldl;
use std::ops::{Add, Mul};
use thiserror::Error;

/// Convenience alias for fallible operations in this module.
type Result<T> = std::result::Result<T, CsapsError>;

/// Convert a small `usize` integer into `T` without `.unwrap()`.
fn usize_to_real<T: Real<T>>(n: usize) -> T {
    let mut acc = T::zero();
    let mut bit_val = T::one();
    let two = bit_val + bit_val;
    let mut rem = n;
    while rem > 0 {
        if rem & 1 == 1 {
            acc += bit_val;
        }
        rem >>= 1;
        if rem > 0 {
            bit_val *= two;
        }
    }
    acc
}

/// A piecewise-polynomial spline in 1D with possibly multi-dimensional values.
///
/// - `ndim`: number of value dimensions (rows of `coeffs`)
/// - `order`: polynomial order (e.g. `4` for cubic)
/// - `pieces`: number of intervals, equals `breaks.len() - 1`
/// - `breaks`: strictly increasing grid points `x_0 < x_1 < ... < x_N`
/// - `coeffs`: shape `(ndim, order * pieces)` as described in the module header
#[derive(Debug, Clone, PartialEq)]
pub struct NdSpline<'a, T>
where
    T: Real<T>,
{
    ndim: usize,
    order: usize,
    pieces: usize,
    breaks: ArrayView1<'a, T>,
    coeffs: Array2<T>,
}

impl<'a, T> NdSpline<'a, T>
where
    T: Real<T>,
{
    /// Constructs a spline from `breaks` and `coeffs`.
    ///
    /// # Panics
    /// - Panics if `breaks.len() < 2`.
    /// - Panics if `coeffs.ncols() == 0` or `coeffs.ncols()` is not divisible by `breaks.len() - 1`.
    #[must_use]
    pub fn new(breaks: ArrayView1<'a, T>, coeffs: Array2<T>) -> NdSpline<'a, T> {
        assert!(breaks.len() >= 2, "`breaks` must contain at least 2 points");
        let c_shape = coeffs.shape();
        let ndim = c_shape[0];
        let pieces = breaks.len() - 1;
        assert!(
            c_shape[1] > 0 && c_shape[1].is_multiple_of(pieces),
            "`coeffs` columns ({}) must be a positive multiple of `pieces` ({pieces})",
            c_shape[1]
        );
        let order = c_shape[1] / pieces;

        NdSpline {
            ndim,
            order,
            pieces,
            breaks,
            coeffs,
        }
    }

    /// Validated constructor for `NdSpline` returning an error instead of panicking on invalid inputs.
    pub fn try_new(breaks: ArrayView1<'a, T>, coeffs: Array2<T>) -> Result<NdSpline<'a, T>> {
        if breaks.len() < 2 {
            return Err(CsapsError::InvalidInputData(
                "`breaks` must contain at least 2 points".to_string(),
            ));
        }
        validate_data_sites(breaks)?;

        if !coeffs.iter().all(|v| v.is_finite()) {
            return Err(CsapsError::InvalidInputData(
                "`coeffs` values must be finite".to_string(),
            ));
        }

        let c_shape = coeffs.shape();
        let pieces = breaks.len() - 1;
        if c_shape[1] == 0 || !c_shape[1].is_multiple_of(pieces) {
            return Err(CsapsError::InvalidInputData(format!(
                "`coeffs` column count ({}) must be a positive multiple of `pieces` ({pieces})",
                c_shape[1]
            )));
        }

        Ok(NdSpline {
            ndim: c_shape[0],
            order: c_shape[1] / pieces,
            pieces,
            breaks,
            coeffs,
        })
    }

    /// Returns the first derivative spline.
    ///
    /// If the original spline has order `k` (e.g. `k=4` for cubic), the derivative has order `k-1`.
    /// For constant splines (`order <= 1`), returns an order-1 zero spline.
    #[must_use]
    pub fn differentiate(&self) -> NdSpline<'a, T> {
        let order = self.order();
        let pieces = self.pieces();
        let ndim = self.ndim();

        if order <= 1 {
            return NdSpline::new(self.breaks, Array2::<T>::zeros((ndim, pieces)));
        }

        let c = self.coeffs(); // shape: (ndim, order * pieces)
        let mut dc = Array2::<T>::zeros((ndim, (order - 1) * pieces));

        // For each power block r (0..order-2), scale by (order-1-r)
        // and copy the corresponding piecewise block.
        for r in 0..(order - 1) {
            let factor = usize_to_real::<T>(order - 1 - r);
            let src = c.slice(s![.., r * pieces..(r + 1) * pieces]);
            let mut dst = dc.slice_mut(s![.., r * pieces..(r + 1) * pieces]);
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * factor;
            }
        }

        NdSpline::new(self.breaks, dc)
    }

    /// Number of output dimensions of the spline.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// Polynomial order (e.g. `4` for cubic).
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Number of pieces (intervals).
    #[must_use]
    pub fn pieces(&self) -> usize {
        self.pieces
    }

    /// Returns a view of the breakpoints.
    #[must_use]
    pub fn breaks(&self) -> ArrayView1<'_, T> {
        self.breaks.view()
    }

    /// Returns a view of the coefficients matrix.
    #[must_use]
    pub fn coeffs(&self) -> ArrayView2<'_, T> {
        self.coeffs.view()
    }

    /// Evaluates the spline at `xi` (1D array) returning a `(ndim, xi.len())` dense array.
    ///
    /// Uses binary search with a monotonicity hint for piece selection and evaluates
    /// the local polynomial via Horner's scheme with fused multiply-add (`mul_add`).
    #[must_use]
    pub fn approximate(&self, xi: ArrayView1<'_, T>) -> Array2<T> {
        Self::approximate_spline(
            self.order,
            self.pieces,
            self.breaks.view(),
            self.coeffs.view(),
            xi,
        )
    }

    /// Implementation detail: evaluate given the raw spline ingredients.
    fn approximate_spline(
        order: usize,
        pieces: usize,
        breaks: ArrayView1<'_, T>,
        coeffs: ArrayView2<'_, T>,
        xi: ArrayView1<'_, T>,
    ) -> Array2<T> {
        let ndim = coeffs.nrows();
        let mut values = Array2::<T>::zeros((ndim, xi.len()));

        if xi.is_empty() || pieces == 0 || order == 0 {
            return values;
        }

        let mut hint = 0usize;

        for (col, &x) in xi.iter().enumerate() {
            if x.is_nan() {
                for d in 0..ndim {
                    values[[d, col]] = T::nan();
                }
                continue;
            }

            let idx = if hint < pieces
                && (hint == 0 || x >= breaks[hint])
                && (hint + 1 == pieces || x < breaks[hint + 1])
            {
                hint
            } else {
                find_piece(breaks, pieces, x)
            };
            hint = idx;

            let t = x - breaks[idx];
            for d in 0..ndim {
                let mut acc = coeffs[[d, idx]];
                for r in 1..order {
                    acc = MulAdd::mul_add(acc, t, coeffs[[d, r * pieces + idx]]);
                }
                values[[d, col]] = acc;
            }
        }

        values
    }
}

/// Binary search for the piece index `idx` in `0..pieces` for a non-NaN coordinate `x`.
fn find_piece<T: Real<T>>(breaks: ArrayView1<'_, T>, pieces: usize, x: T) -> usize {
    let mut lo = 0usize;
    let mut hi = pieces - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if breaks[mid + 1] <= x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Trait bound capturing the numeric capabilities we need for real-valued splines.
pub trait Real<T>:
    Num
    + NdFloat
    + Default
    + AlmostEqual
    + Float
    + for<'r> std::ops::DivAssign<&'r T>
    + MulAdd<Output = T>
{
}

/// Helper trait for references used in generic arithmetic contexts.
pub trait RealRef<S, T>: Add<S, Output = T> + Mul<S, Output = T> {}

impl Real<f32> for f32 {}
impl Real<f64> for f64 {}

impl RealRef<&f32, f32> for &f32 {}
impl RealRef<&f64, f64> for &f64 {}

/// High-level builder for cubic smoothing splines.
///
/// Given data sites `x` (strictly increasing) and samples `y` (possibly multi-dimensional
/// along some `axis`), this type builds an `NdSpline` that balances data fidelity and
/// smoothness via a parameter `smooth \in [0, 1]` (automatically estimated if omitted).
#[derive(Debug, Clone)]
pub struct CubicSmoothingSpline<'a, T, D>
where
    T: Real<T>,
    for<'r> &'r T: RealRef<&'r T, T>,
    D: Dimension,
{
    x: ArrayView1<'a, T>,
    y: ArrayView<'a, T, D>,
    axis: Option<Axis>,
    weights: Option<ArrayView1<'a, T>>,
    smooth: Option<T>,
    spline: Option<NdSpline<'a, T>>,
}

impl<'a, T, D> CubicSmoothingSpline<'a, T, D>
where
    T: Real<T>,
    for<'r> &'r T: RealRef<&'r T, T>,
    D: Dimension,
{
    /// Evaluate the already-built spline at `xi`, restoring the original `y` shape with the
    /// sample axis length replaced by `xi.len()`.
    fn approximate_values(&self, xi: ArrayView1<'_, T>) -> Result<Array<T, D>> {
        let (Some(axis), Some(spline)) = (self.axis, self.spline.as_ref()) else {
            return Err(CsapsError::InvalidInputData(
                "The spline has not been computed, use `build` method before".to_string(),
            ));
        };

        let mut shape_tmp = self.y.shape().to_owned();
        shape_tmp[axis.0] = xi.len();

        let shape: D = dim_from_vec(self.y.ndim(), shape_tmp);

        // Spline evaluation is done in 2D (features x samples), then reshaped back.
        let yi_2d = spline.approximate(xi);
        from_2d_owned(yi_2d, shape, axis)
    }

    /// Validate inputs required for building the spline.
    fn validate_build_param(&self) -> Result<()> {
        let x_size = self.x.len();

        if x_size < 2 {
            return Err(CsapsError::InvalidInputData(
                "The size of data vectors must be greater or equal to 2".to_string(),
            ));
        }

        validate_data_sites(self.x)?;

        if self.y.ndim() == 0 {
            return Err(CsapsError::InvalidInputData(
                "`y` has zero dimensionality".to_string(),
            ));
        }

        if !self.y.iter().all(|v| v.is_finite()) {
            return Err(CsapsError::InvalidInputData(
                "`y` values must be finite".to_string(),
            ));
        }

        // Default to the last axis if `axis` is not specified.
        let default_axis = Axis(self.y.ndim() - 1);
        let axis = self.axis.unwrap_or(default_axis);

        if axis > default_axis {
            return Err(CsapsError::InvalidInputData(format!(
                "`axis` value ({}) is out of bounds `y` dimensionality ({})",
                axis.0,
                self.y.ndim()
            )));
        }

        // Ensure sample count along `axis` matches `x`.
        let y_size = self.y.len_of(axis);

        if x_size != y_size {
            return Err(CsapsError::InvalidInputData(format!(
                "The shape[{}] ({}) of `y` data is not equal to `x` size ({})",
                axis.0, y_size, x_size
            )));
        }

        // Optional weights must match the number of sites and be finite and strictly positive.
        if let Some(weights) = self.weights {
            let w_size = weights.len();

            if w_size != x_size {
                return Err(CsapsError::InvalidInputData(format!(
                    "`weights` size ({w_size}) is not equal to `x` size ({x_size})"
                )));
            }

            if weights
                .iter()
                .any(|&w| !w.is_finite() || w <= T::zero() || !(T::one() / w).is_finite())
            {
                return Err(CsapsError::InvalidInputData(
                    "`weights` values must be finite and strictly positive (> 0)".to_string(),
                ));
            }
        }

        // Optional smooth must be within [0, 1].
        if let Some(smooth) = self.smooth {
            validate_smooth_value(smooth)?;
        }

        Ok(())
    }

    /// Validate inputs required for evaluation.
    fn validate_approximate_param(&self, xi: ArrayView1<'_, T>) -> Result<()> {
        if xi.is_empty() {
            return Err(CsapsError::InvalidInputData(
                "The size of `xi` vector must be greater or equal to 1".to_string(),
            ));
        }

        if !xi.iter().all(|v| v.is_finite()) {
            return Err(CsapsError::InvalidInputData(
                "`xi` values must be finite".to_string(),
            ));
        }

        if self.spline.is_none() {
            return Err(CsapsError::InvalidInputData(
                "The spline has not been computed, use `build` method before".to_string(),
            ));
        }

        Ok(())
    }

    /// Core fitting routine: assembles sparse operators and solves for cubic coefficients.
    ///
    /// This follows the standard cubic smoothing spline formulation with parameter `smooth` in [0,1]
    /// balancing data fidelity and roughness. When `smooth` is not provided, a simple trace-based
    /// heuristic is used to pick a reasonable value.
    fn build_spline(&mut self) -> Result<()> {
        let one = T::one();
        let two = one + one;
        let three = two + one;
        let six = three + three;

        let breaks = self.x;

        // Work on a 2D view where columns are samples along the chosen axis.
        let axis = self.axis.unwrap_or_else(|| Axis(self.y.ndim() - 1));
        self.axis = Some(axis);

        let y = to_2d(self.y.view(), axis)?;
        let pcount = breaks.len();

        // Degenerate case: 2 data sites -> exact line represented with cubic order=4 layout.
        if pcount == 2 {
            let dydx = diff(y.view(), Some(Axis(1))) / &diff(breaks.view(), None);
            let mut coeffs = Array2::<T>::zeros((y.nrows(), 4));
            coeffs.column_mut(2).assign(&dydx.column(0));
            coeffs.column_mut(3).assign(&y.column(0));

            self.smooth.get_or_insert(one);
            self.spline = Some(NdSpline::new(breaks, coeffs));

            return Ok(());
        }

        // Exact direct solution for smooth == 0.0 (weighted linear regression) avoids O(N^4) ill-conditioning.
        if self.smooth == Some(T::zero()) {
            let coeffs = fit_weighted_linear(breaks, y.view(), self.weights)?;
            self.spline = Some(NdSpline::new(breaks, coeffs));
            return Ok(());
        }

        let dx = diff(breaks.view(), None);
        let dydx = diff(y.view(), Some(Axis(1))) / &dx; // first divided differences

        let inv_sqrt_w = self.weights.map(|w| w.mapv(|wi| one / wi.sqrt()));

        // Build Q^T W^{-1/2}, where Q encodes first differences scaled by 1/dx and W^{-1} = diag(1/w).
        let qtw = {
            let odx = dx.mapv(|d| one / d);
            let mut odx_head = odx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
            let mut odx_tail = odx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
            let mut odx_body = -(&odx_tail + &odx_head);

            if let Some(ref isw) = inv_sqrt_w {
                odx_head *= &isw.slice(s![..(pcount - 2)]);
                odx_body *= &isw.slice(s![1..(pcount - 1)]);
                odx_tail *= &isw.slice(s![2..]);
            }

            let diags_qt = concatenate![Axis(0), odx_head, odx_body, odx_tail];
            diags(&diags_qt, &[0, 1, 2], (pcount - 2, pcount))
        };

        // Q^T W^{-1} Q = (Q^T W^{-1/2})(W^{-1/2} Q)
        let qtwq = &qtw * &qtw.transpose_view();

        // Roughness penalty matrix `R` (tridiagonal over interior knots).
        let (r, trace_r) = {
            let dx_head = dx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
            let dx_tail = dx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
            let dx_body = (&dx_tail + &dx_head) * two;
            let trace_r = dx_body.sum();
            let diags_r = concatenate![Axis(0), dx_tail, dx_body, dx_head];

            (
                diags(&diags_r, &[-1, 0, 1], (pcount - 2, pcount - 2)),
                trace_r,
            )
        };

        // Determine smoothing parameter via trace ratio heuristic if omitted.
        let smooth = if let Some(s) = self.smooth {
            s
        } else {
            let trace_qtwq = qtw
                .data()
                .iter()
                .map(|&v| v * v)
                .fold(T::zero(), |acc, v| acc + v);
            if !(trace_qtwq > T::zero() && trace_qtwq.is_finite() && trace_r.is_finite()) {
                return Err(CsapsError::SolverError(
                    "Unable to determine automatic smoothing parameter from data".to_string(),
                ));
            }
            one / (one + trace_r / (six * trace_qtwq))
        };

        drop(qtw);

        let s1 = six * (one - smooth);

        // Solve ( s1 * Q^T W^{-1} Q + smooth * R ) * u = diff(dydx)
        let usol = {
            let a = {
                let a1 = qtwq.map(|el| *el * s1);
                let a2 = r.map(|el| *el * smooth);

                drop(qtwq);
                drop(r);

                &a1 + &a2
            };

            let b = diff(&dydx, Some(Axis(1))).t().to_owned();
            drop(dydx);

            solve(&a, &b)?
        };

        // Recover cubic coefficients per piece in the layout expected by `NdSpline`.
        let coeffs = {
            let vpad = |arr: &Array2<T>| -> Array2<T> {
                let mut out = Array2::<T>::zeros((arr.nrows() + 2, arr.ncols()));
                out.slice_mut(s![1..=arr.nrows(), ..]).assign(arr);
                out
            };

            let dx_col = dx.insert_axis(Axis(1));

            // Interpolated ordinates per knot after smoothing: yi = y^T - s1 * W^{-1} * d2.
            let yi = {
                let d1 = diff(&vpad(&usol), Some(Axis(0))) / &dx_col;
                let d2 = diff(&vpad(&d1), Some(Axis(0)));
                drop(d1);

                // Broadcast row scaling (s1 / w[i]) across columns of d2 instead of sparse matmul.
                let wd2 = match self.weights {
                    Some(w) => {
                        let scale_factors = w.mapv(|wi| s1 / wi);
                        &d2 * &scale_factors.insert_axis(Axis(1))
                    }
                    None => &d2 * s1,
                };

                &y.t() - &wd2
            };

            // Cubic coefficients broken into blocks per power (highest -> lowest).
            let c3 = vpad(&(usol * smooth));
            let c3_head = c3.slice(s![..-1, ..]);
            let c3_tail = c3.slice(s![1.., ..]);

            let p1 = diff(&c3, Some(Axis(0))) / &dx_col; // p^3 block
            let p2 = &c3_head * three; // p^2 block
            let p3 = diff(&yi, Some(Axis(0))) / &dx_col - (&c3_head * two + c3_tail) * &dx_col; // p^1 block
            let p4 = yi.slice(s![..-1, ..]); // p^0 block

            let pieces = pcount - 1;
            let ndim = y.nrows();
            let mut coeffs = Array2::<T>::zeros((ndim, 4 * pieces));
            coeffs.slice_mut(s![.., 0..pieces]).assign(&p1.t());
            coeffs.slice_mut(s![.., pieces..2 * pieces]).assign(&p2.t());
            coeffs
                .slice_mut(s![.., 2 * pieces..3 * pieces])
                .assign(&p3.t());
            coeffs
                .slice_mut(s![.., 3 * pieces..4 * pieces])
                .assign(&p4.t());
            coeffs
        };

        self.smooth = Some(smooth);
        self.spline = Some(NdSpline::new(breaks, coeffs));

        Ok(())
    }

    /// Create a builder from sites `x` and samples `y`.
    #[must_use]
    pub fn new<X, Y>(x: X, y: Y) -> Self
    where
        X: AsArray<'a, T>,
        Y: AsArray<'a, T, D>,
    {
        CubicSmoothingSpline {
            x: x.into(),
            y: y.into(),
            axis: None,
            weights: None,
            smooth: None,
            spline: None,
        }
    }

    /// Select the axis of `y` along which samples are indexed (defaults to the last axis).
    #[must_use]
    pub fn with_axis(mut self, axis: Axis) -> Self {
        self.invalidate();
        self.axis = Some(axis);
        self
    }

    /// Attach pointwise weights (same length as `x`, strictly positive and finite).
    #[must_use]
    pub fn with_weights<W>(mut self, weights: W) -> Self
    where
        W: AsArray<'a, T>,
    {
        self.invalidate();
        self.weights = Some(weights.into());
        self
    }

    /// Set the smoothing parameter in `[0, 1]`.
    #[must_use]
    pub fn with_smooth(mut self, smooth: T) -> Self {
        self.invalidate();
        self.smooth = Some(smooth);
        self
    }

    /// Evaluate the built spline on `xi`.
    pub fn approximate<'xi, X>(&self, xi: X) -> Result<Array<T, D>>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        let xi = xi.into();
        self.validate_approximate_param(xi)?;

        self.approximate_values(xi)
    }

    /// Borrow the built `NdSpline`, if available (after `build`).
    #[must_use]
    pub fn spline(&self) -> Option<&NdSpline<'a, T>> {
        self.spline.as_ref()
    }

    /// Return the smoothing parameter (either user-provided or automatically computed after `build`).
    #[must_use]
    pub fn smooth(&self) -> Option<T> {
        self.smooth
    }

    /// Invalidate the cached spline after changing build parameters.
    fn invalidate(&mut self) {
        self.spline = None;
    }

    /// Validate inputs and build the spline in-place.
    pub fn build(mut self) -> Result<Self> {
        self.validate_build_param()?;
        self.build_spline()?;
        Ok(self)
    }
}

/// Exact weighted linear regression for `smooth == 0.0`, returning order-4 piecewise coefficients.
fn fit_weighted_linear<T: Real<T>>(
    breaks: ArrayView1<'_, T>,
    y: ArrayView2<'_, T>,
    weights: Option<ArrayView1<'_, T>>,
) -> Result<Array2<T>> {
    let pcount = breaks.len();
    let pieces = pcount - 1;
    let ndim = y.nrows();

    let w_sum = match weights {
        Some(w) => w.sum(),
        None => usize_to_real::<T>(pcount),
    };
    if !(w_sum > T::zero() && w_sum.is_finite()) {
        return Err(CsapsError::SolverError(
            "Invalid total weight sum in linear regression".to_string(),
        ));
    }

    let x_mean = match weights {
        Some(w) => {
            breaks
                .iter()
                .zip(w.iter())
                .fold(T::zero(), |acc, (&xi, &wi)| acc + wi * xi)
                / w_sum
        }
        None => breaks.sum() / w_sum,
    };

    let s_xx = match weights {
        Some(w) => breaks
            .iter()
            .zip(w.iter())
            .fold(T::zero(), |acc, (&xi, &wi)| {
                let dx = xi - x_mean;
                acc + wi * dx * dx
            }),
        None => breaks.iter().fold(T::zero(), |acc, &xi| {
            let dx = xi - x_mean;
            acc + dx * dx
        }),
    };

    if !(s_xx > T::zero() && s_xx.is_finite()) {
        return Err(CsapsError::SolverError(
            "Degenerate data site variance in linear regression".to_string(),
        ));
    }

    let mut coeffs = Array2::<T>::zeros((ndim, 4 * pieces));

    for d in 0..ndim {
        let y_row = y.row(d);
        let y_mean = match weights {
            Some(w) => {
                y_row
                    .iter()
                    .zip(w.iter())
                    .fold(T::zero(), |acc, (&yi, &wi)| acc + wi * yi)
                    / w_sum
            }
            None => y_row.sum() / w_sum,
        };

        let s_xy = match weights {
            Some(w) => breaks
                .iter()
                .zip(y_row.iter())
                .zip(w.iter())
                .fold(T::zero(), |acc, ((&xi, &yi), &wi)| {
                    acc + wi * (xi - x_mean) * (yi - y_mean)
                }),
            None => breaks
                .iter()
                .zip(y_row.iter())
                .fold(T::zero(), |acc, (&xi, &yi)| {
                    acc + (xi - x_mean) * (yi - y_mean)
                }),
        };

        let beta = s_xy / s_xx;
        if !beta.is_finite() {
            return Err(CsapsError::SolverError(
                "Non-finite slope in linear regression".to_string(),
            ));
        }

        for j in 0..pieces {
            coeffs[[d, 2 * pieces + j]] = beta;
            coeffs[[d, 3 * pieces + j]] = y_mean + beta * (breaks[j] - x_mean);
        }
    }

    Ok(coeffs)
}

/// First forward difference along `axis` (default: last axis).
fn diff<'a, T, D, V>(data: V, axis: Option<Axis>) -> Array<T, D>
where
    T: Real<T> + 'a,
    D: Dimension,
    V: AsArray<'a, T, D>,
{
    let data_view = data.into();
    let axis = axis.unwrap_or_else(|| Axis(data_view.ndim() - 1));

    let head = data_view.slice_axis(axis, Slice::from(..-1));
    let tail = data_view.slice_axis(axis, Slice::from(1..));

    &tail - &head
}

/// Permute and reshape an N-D array to 2-D `(prod(other_axes), axis_len)`.
/// Uses a zero-copy view when strides allow, falling back to a contiguous copy otherwise.
fn to_2d<'a, T: 'a + Clone, D, I>(data: I, axis: Axis) -> Result<CowArray<'a, T, Ix2>>
where
    D: Dimension,
    I: AsArray<'a, T, D>,
{
    let data_view = data.into();
    let ndim = data_view.ndim();

    // Move `axis` to the end.
    let mut axes_tmp: Vec<usize> = (0..ndim).collect();
    axes_tmp.remove(axis.0);
    axes_tmp.push(axis.0);

    let axes: D = dim_from_vec(ndim, axes_tmp);

    let shape = data_view.shape().to_vec();
    let axis_size = shape[axis.0];
    let other_numel: usize = shape
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != axis.0)
        .map(|(_, &s)| s)
        .product();
    let new_shape = [other_numel, axis_size];

    let permuted = data_view.permuted_axes(axes);
    if let Ok(view_2d) = permuted.clone().into_shape_with_order(new_shape) {
        return Ok(CowArray::from(view_2d));
    }

    match permuted
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order(new_shape)
    {
        Ok(owned_2d) => Ok(CowArray::from(owned_2d)),
        Err(error) => Err(CsapsError::ReshapeTo2d {
            input_shape: shape,
            output_shape: new_shape.to_vec(),
            axis: axis.0,
            source: error,
        }),
    }
}

/// Inverse of `to_2d` for an owned 2-D matrix: reshape `(m, n)` to `shape` with sample axis at `axis`.
fn from_2d_owned<T, D, S>(data: Array2<T>, shape: S, axis: Axis) -> Result<Array<T, S::Dim>>
where
    T: Clone,
    D: Dimension,
    S: IntoDimension<Dim = D>,
{
    let shape = shape.into_dimension();
    let ndim = shape.ndim();

    // Compute the temporary shape with the sample axis at the end.
    let mut new_shape_vec = shape.slice().to_vec();
    new_shape_vec.remove(axis.0);
    new_shape_vec.push(shape[axis.0]);

    let new_shape: D = dim_from_vec(ndim, new_shape_vec.clone());
    let input_shape = data.shape().to_vec();

    match data.into_shape_with_order(new_shape) {
        Ok(arr_nd) => {
            if axis.0 == ndim - 1 {
                Ok(arr_nd)
            } else {
                // Permute axes back so that the sample axis is at `axis`.
                let mut axes_tmp: Vec<usize> = (0..ndim).collect();
                let end_axis = axes_tmp.pop().unwrap_or(ndim - 1);
                axes_tmp.insert(axis.0, end_axis);

                let axes: D = dim_from_vec(ndim, axes_tmp);
                Ok(arr_nd.permuted_axes(axes).as_standard_layout().into_owned())
            }
        }
        Err(error) => Err(CsapsError::ReshapeFrom2d {
            input_shape,
            output_shape: new_shape_vec,
            axis: axis.0,
            source: error,
        }),
    }
}

/// Create a sparse matrix from provided diagonals and offsets.
///
/// - `diags` is shaped `(num_diagonals, max_len)`; each row provides a diagonal's values.
/// - `offsets` lists the diagonal offsets (negative=below main, positive=above main).
/// - `shape` is the resulting CSR matrix shape.
fn diags<T>(diags: &Array2<T>, offsets: &[isize], shape: Shape) -> CsMat<T>
where
    T: Real<T>,
{
    let (rows, cols) = shape;

    let numel_and_indices = |offset: isize| {
        let mut i: usize = 0;
        let mut j: usize = 0;

        if offset < 0 {
            i = offset.unsigned_abs();
        } else {
            j = offset.cast_unsigned();
        }

        (rows.saturating_sub(i).min(cols.saturating_sub(j)), i, j)
    };

    let mut mat = TriMat::<T>::new(shape);

    for (k, &offset) in offsets.iter().enumerate() {
        let (n, i, j) = numel_and_indices(offset);
        if n == 0 {
            continue;
        }

        let diag_row = diags.row(k);

        let row_head = || diag_row.slice(s![..n]);
        let row_tail = || diag_row.slice(s![-(n as isize)..]);

        // When the matrix is rectangular, pick the portion of the diagonal that fits.
        let diag = if offset >= 0 {
            if rows >= cols { row_tail() } else { row_head() }
        } else if rows >= cols {
            row_head()
        } else {
            row_tail()
        };

        for l in 0..n {
            mat.add_triplet(l + i, l + j, diag[l]);
        }
    }

    mat.to_csr()
}

/// Solve `A * X = B` where `A` is sparse symmetric (CSR), `B` is dense with column RHS.
/// Factors `A` once and solves across all RHS columns via `sprs_ldl`.
fn solve<T>(a: &CsMat<T>, b: &Array2<T>) -> Result<Array2<T>>
where
    T: Real<T>,
{
    let n = b.nrows();
    let mut x = Array2::<T>::zeros(b.raw_dim());

    if n == 1 {
        let pivot = a.get(0, 0).copied().unwrap_or_else(T::zero);
        if pivot == T::zero() || !pivot.is_finite() {
            return Err(CsapsError::SolverError(
                "Zero or non-finite pivot in 1x1 linear system".to_string(),
            ));
        }
        x.assign(&(b / pivot));
        if !x.iter().all(|v| v.is_finite()) {
            return Err(CsapsError::SolverError(
                "Non-finite solution in 1x1 linear system".to_string(),
            ));
        }
        return Ok(x);
    }

    let ldl = Ldl::new()
        .check_symmetry(SymmetryCheck::DontCheckSymmetry)
        .fill_in_reduction(FillInReduction::NoReduction)
        .numeric(a.view())
        .map_err(|e| CsapsError::SolverError(e.to_string()))?;

    let mut rhs = vec![T::zero(); n];

    for (b_col, mut x_col) in b.axis_iter(Axis(1)).zip(x.axis_iter_mut(Axis(1))) {
        for (dst, &src) in rhs.iter_mut().zip(b_col.iter()) {
            *dst = src;
        }
        let sol = ldl.solve(&rhs);
        for (dst, &src) in x_col.iter_mut().zip(sol.iter()) {
            if !src.is_finite() {
                return Err(CsapsError::SolverError(
                    "Non-finite entry produced by LDLT solver".to_string(),
                ));
            }
            *dst = src;
        }
    }

    Ok(x)
}

/// Errors surfaced by this module.
#[derive(Error, Debug)]
pub enum CsapsError {
    #[error("Invalid input: {0}")]
    InvalidInputData(String),

    #[error("Linear system solver failed: {0}")]
    SolverError(String),

    #[error(
        "Cannot reshape 2-d array with shape {input_shape:?} \
         to {}-d array with shape {output_shape:?} by axis {axis}. Error: {source}",
        output_shape.len()
    )]
    ReshapeFrom2d {
        input_shape: Vec<usize>,
        output_shape: Vec<usize>,
        axis: usize,
        #[source]
        source: ShapeError,
    },

    #[error(
        "Cannot reshape {}-d array with shape {input_shape:?} by axis {axis} \
         to 2-d array with shape {output_shape:?}. Error: {source}",
        input_shape.len()
    )]
    ReshapeTo2d {
        input_shape: Vec<usize>,
        output_shape: Vec<usize>,
        axis: usize,
        #[source]
        source: ShapeError,
    },
}

/// Ensure `x` is finite, strictly increasing, and free of representable spacing under/overflow.
fn validate_data_sites<T>(x: ArrayView1<'_, T>) -> Result<()>
where
    T: Real<T>,
{
    if !x.iter().all(|v| v.is_finite()) {
        return Err(CsapsError::InvalidInputData(
            "Data site values must be finite".to_string(),
        ));
    }

    for w in x.windows(2) {
        let e1 = w[0];
        let e2 = w[1];
        if e2.partial_cmp(&e1) != Some(std::cmp::Ordering::Greater) || e2.almost_equals(e1) {
            return Err(CsapsError::InvalidInputData(
                "Data site values must satisfy the condition: x1 < x2 < ... < xN".to_string(),
            ));
        }

        let dx = e2 - e1;
        let odx = T::one() / dx;
        let odx2 = odx * odx;
        if !(dx.is_finite()
            && dx > T::zero()
            && odx.is_finite()
            && odx2.is_finite()
            && odx2 > T::zero())
        {
            return Err(CsapsError::InvalidInputData(
                "Data site spacing is out of representable numerical range".to_string(),
            ));
        }
    }

    Ok(())
}

/// Validate that `smooth` is finite and lies in `[0, 1]`.
fn validate_smooth_value<T>(smooth: T) -> Result<()>
where
    T: Real<T>,
{
    if !smooth.is_finite() || !(T::zero()..=T::one()).contains(&smooth) {
        return Err(CsapsError::InvalidInputData(format!(
            "`smooth` value must be finite and in range 0..1, given {smooth:?}"
        )));
    }

    Ok(())
}

/// Convert a `Vec<usize>` into an `ndarray::Dimension` of rank `ndim`.
fn dim_from_vec<D>(ndim: usize, dimv: Vec<usize>) -> D
where
    D: Dimension,
{
    let mut dim = D::zeros(ndim);
    for (slot, val) in dim.as_array_view_mut().iter_mut().zip(dimv) {
        *slot = val;
    }
    dim
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, Array3, Axis};

    fn assert_close(a: f64, b: f64, tol: f64, ctx: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{ctx}: expected {b}, got {a} (diff = {}, tol = {tol})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_interpolation_smooth_one_and_natural_bc() {
        let x = vec![0.0_f64, 0.7, 1.9, 3.1, 4.5, 6.0];
        let y = vec![1.0_f64, -0.5, 2.3, 0.2, -1.1, 3.4];

        let fitted = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(1.0)
            .build()
            .unwrap();

        let yi = fitted.approximate(&x).unwrap();
        for (i, (&expected, &actual)) in y.iter().zip(yi.iter()).enumerate() {
            assert_close(actual, expected, 1e-11, &format!("node {i}"));
        }

        // Verify natural boundary conditions: S''(x_0) == 0 and S''(x_{N-1}) == 0
        let d2 = fitted.spline().unwrap().differentiate().differentiate();
        let endpoints = Array1::from_vec(vec![x[0], x[x.len() - 1]]);
        let d2_vals = d2.approximate(endpoints.view());
        assert_close(d2_vals[[0, 0]], 0.0, 1e-11, "left natural BC");
        assert_close(d2_vals[[0, 1]], 0.0, 1e-11, "right natural BC");
    }

    #[test]
    fn test_linear_regression_smooth_zero_unweighted_and_weighted() {
        let x = vec![1.0_f64, 2.0, 3.5, 5.0, 7.0];
        let y = vec![2.1_f64, 3.9, 6.2, 10.5, 13.8];
        let w = vec![1.0_f64, 4.0, 0.5, 2.0, 3.0];

        // Analytical WLS: y_hat(x) = alpha + beta * x
        let w_sum: f64 = w.iter().sum();
        let x_bar: f64 = x.iter().zip(&w).map(|(xi, wi)| xi * wi).sum::<f64>() / w_sum;
        let y_bar: f64 = y.iter().zip(&w).map(|(yi, wi)| yi * wi).sum::<f64>() / w_sum;
        let s_xx: f64 = x
            .iter()
            .zip(&w)
            .map(|(xi, wi)| wi * (xi - x_bar).powi(2))
            .sum();
        let s_xy: f64 = x
            .iter()
            .zip(&y)
            .zip(&w)
            .map(|((xi, yi), wi)| wi * (xi - x_bar) * (yi - y_bar))
            .sum();
        let beta = s_xy / s_xx;
        let alpha = y_bar - beta * x_bar;

        let xi = vec![0.0_f64, 2.5, 4.2, 8.0];
        let fitted_w = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&w)
            .with_smooth(0.0)
            .build()
            .unwrap();
        let yi_w = fitted_w.approximate(&xi).unwrap();
        for (i, &xq) in xi.iter().enumerate() {
            assert_close(yi_w[i], alpha + beta * xq, 1e-12, &format!("WLS at {i}"));
        }

        // Unweighted OLS
        let n = x.len() as f64;
        let ux_bar = x.iter().sum::<f64>() / n;
        let uy_bar = y.iter().sum::<f64>() / n;
        let us_xx: f64 = x.iter().map(|xi| (xi - ux_bar).powi(2)).sum();
        let us_xy: f64 = x
            .iter()
            .zip(&y)
            .map(|(xi, yi)| (xi - ux_bar) * (yi - uy_bar))
            .sum();
        let u_beta = us_xy / us_xx;
        let u_alpha = uy_bar - u_beta * ux_bar;

        let fitted_u = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(0.0)
            .build()
            .unwrap();
        let yi_u = fitted_u.approximate(&xi).unwrap();
        for (i, &xq) in xi.iter().enumerate() {
            assert_close(
                yi_u[i],
                u_alpha + u_beta * xq,
                1e-12,
                &format!("OLS at {i}"),
            );
        }
    }

    #[test]
    fn test_smooth_zero_f32_large_n_well_conditioned() {
        let n = 120usize;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
        let y: Vec<f32> = x.iter().map(|&xi| 2.5 * xi - 1.25).collect();

        let fitted = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(0.0)
            .build()
            .unwrap();
        let xi = vec![0.0_f32, 5.5, 11.9];
        let yi = fitted.approximate(&xi).unwrap();
        for (&xq, &yq) in xi.iter().zip(yi.iter()) {
            let expected = 2.5 * xq - 1.25;
            assert!(
                (yq - expected).abs() < 1e-4,
                "f32 smooth=0 failed at {xq}: got {yq}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_small_point_counts_two_and_three() {
        // N = 2: linear piece in cubic order-4 layout
        let x2 = vec![1.0_f64, 3.0];
        let y2 = vec![2.0_f64, 6.0];
        let s2 = CubicSmoothingSpline::new(&x2, &y2)
            .with_smooth(0.4)
            .build()
            .unwrap();
        assert_eq!(s2.smooth(), Some(0.4));
        assert_eq!(s2.spline().unwrap().order(), 4);
        let yi2 = s2.approximate(&[1.0, 2.0, 3.0]).unwrap();
        assert_close(yi2[0], 2.0, 1e-12, "N=2 left");
        assert_close(yi2[1], 4.0, 1e-12, "N=2 mid");
        assert_close(yi2[2], 6.0, 1e-12, "N=2 right");

        // Second derivative of N=2 spline must be 0 without panicking
        let d2 = s2.spline().unwrap().differentiate().differentiate();
        let d2_vals = d2.approximate(Array1::from_vec(vec![2.0]).view());
        assert_close(d2_vals[[0, 0]], 0.0, 1e-12, "N=2 second deriv");

        // N = 3: exercises the 1x1 solver path
        let x3 = vec![0.0_f64, 1.0, 2.0];
        let y3 = vec![0.0_f64, 1.0, 0.0];
        let s3 = CubicSmoothingSpline::new(&x3, &y3)
            .with_smooth(1.0)
            .build()
            .unwrap();
        let yi3 = s3.approximate(&x3).unwrap();
        assert_close(yi3[0], 0.0, 1e-12, "N=3 node 0");
        assert_close(yi3[1], 1.0, 1e-12, "N=3 node 1");
        assert_close(yi3[2], 0.0, 1e-12, "N=3 node 2");
    }

    #[test]
    fn test_auto_smooth_getter_and_weights_effect() {
        let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = vec![0.0_f64, 2.0, 0.5, 3.0, 4.0];

        let auto = CubicSmoothingSpline::new(&x, &y).build().unwrap();
        let s = auto.smooth().expect("auto smooth should be stored");
        assert!(s > 0.0 && s < 1.0, "auto smooth {s} out of (0, 1)");

        // Explicit unit weights must match unweighted result
        let unit_w = vec![1.0_f64; x.len()];
        let with_unit_w = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&unit_w)
            .build()
            .unwrap();
        let xi = vec![0.5_f64, 1.5, 2.5, 3.5];
        let yi_auto = auto.approximate(&xi).unwrap();
        let yi_unit = with_unit_w.approximate(&xi).unwrap();
        for i in 0..xi.len() {
            assert_close(yi_unit[i], yi_auto[i], 1e-12, "unit weights equivalence");
        }

        // Heavily weighting point 2 pulls the smoothed curve closer to y[2]
        let heavy_w = vec![1.0_f64, 1.0, 1000.0, 1.0, 1.0];
        let weighted = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&heavy_w)
            .with_smooth(0.5)
            .build()
            .unwrap();
        let unweighted = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(0.5)
            .build()
            .unwrap();
        let at_2_w = weighted.approximate(&[2.0]).unwrap()[0];
        let at_2_u = unweighted.approximate(&[2.0]).unwrap()[0];
        assert!(
            (at_2_w - y[2]).abs() < (at_2_u - y[2]).abs(),
            "high weight did not pull spline closer to y[2]"
        );
    }

    #[test]
    fn test_multidim_2d_and_3d_all_axes() {
        let x = vec![0.0_f64, 1.0, 2.5, 4.0, 5.0];
        let xi = vec![0.5_f64, 2.0, 3.5];

        // 2D with Axis(0) (samples along rows, shape (5, 3))
        let y2_axis0 = Array2::from_shape_fn((5, 3), |(i, c)| (i as f64).sin() + 0.5 * (c as f64));
        let fit_2d_0 = CubicSmoothingSpline::new(&x, &y2_axis0)
            .with_axis(Axis(0))
            .with_smooth(0.7)
            .build()
            .unwrap();
        let res_2d_0 = fit_2d_0.approximate(&xi).unwrap();
        assert_eq!(res_2d_0.shape(), &[3, 3]);

        for c in 0..3 {
            let col_1d = y2_axis0.column(c).to_owned();
            let expected = CubicSmoothingSpline::new(&x, &col_1d)
                .with_smooth(0.7)
                .build()
                .unwrap()
                .approximate(&xi)
                .unwrap();
            for r in 0..xi.len() {
                assert_close(res_2d_0[[r, c]], expected[r], 1e-11, "2D Axis(0)");
            }
        }

        // 3D array with shape (2, 5, 3), testing Axis(1) (middle axis!)
        let y3 = Array3::from_shape_fn((2, 5, 3), |(a, i, b)| {
            (a as f64 + 1.0) * x[i].powi(2) - (b as f64) * x[i]
        });
        let fit_3d_1 = CubicSmoothingSpline::new(&x, &y3)
            .with_axis(Axis(1))
            .with_smooth(0.85)
            .build()
            .unwrap();
        let res_3d_1 = fit_3d_1.approximate(&xi).unwrap();
        assert_eq!(res_3d_1.shape(), &[2, 3, 3]);

        for a in 0..2 {
            for b in 0..3 {
                let fiber: Array1<f64> = y3.slice(s![a, .., b]).to_owned();
                let expected = CubicSmoothingSpline::new(&x, &fiber)
                    .with_smooth(0.85)
                    .build()
                    .unwrap()
                    .approximate(&xi)
                    .unwrap();
                for r in 0..xi.len() {
                    assert_close(res_3d_1[[a, r, b]], expected[r], 1e-11, "3D Axis(1)");
                }
            }
        }
    }

    #[test]
    fn test_differentiate_exact_cubic_and_finite_diff() {
        // Use sin(x) with fine grid and compare 1st derivative against central finite differences
        let x: Vec<f64> = (0..=40).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|&v| v.sin()).collect();

        let fitted = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(1.0)
            .build()
            .unwrap();
        let sp = fitted.spline().unwrap();
        let d1 = sp.differentiate();
        let d2 = d1.differentiate();
        let d3 = d2.differentiate();
        let d4 = d3.differentiate(); // order 1 -> zero spline without panic

        let q = Array1::from_vec(vec![0.55, 1.23, 2.71]);
        let h = 1e-6;
        let q_plus = &q + h;
        let q_minus = &q - h;

        let fd1 = (sp.approximate(q_plus.view()) - sp.approximate(q_minus.view())) / (2.0 * h);
        let d1_val = d1.approximate(q.view());
        let d2_val = d2.approximate(q.view());
        let d4_val = d4.approximate(q.view());

        for i in 0..q.len() {
            assert_close(d1_val[[0, i]], fd1[[0, i]], 1e-7, "1st derivative vs FD");
            assert_close(d1_val[[0, i]], q[i].cos(), 1e-5, "sin' == cos");
            assert_close(d2_val[[0, i]], -q[i].sin(), 1e-3, "sin'' == -sin");
            assert_close(d4_val[[0, i]], 0.0, 1e-12, "4th derivative of cubic == 0");
        }
    }

    #[test]
    fn test_evaluation_edge_cases() {
        let x = vec![1.0_f64, 2.0, 3.0, 4.0];
        let y = vec![1.0_f64, 4.0, 9.0, 16.0];

        let fitted = CubicSmoothingSpline::new(&x, &y)
            .with_smooth(1.0)
            .build()
            .unwrap();
        let sp = fitted.spline().unwrap();

        // Empty xi on NdSpline::approximate should return shape (1, 0) without panicking
        let empty: Vec<f64> = vec![];
        let empty_res = sp.approximate(ArrayView1::from(&empty));
        assert_eq!(empty_res.shape(), &[1, 0]);

        // Unsorted xi + exact knot hits + extrapolation must match sorted evaluation
        let unsorted = vec![3.5, 0.0, 2.0, 5.0, 1.0, 4.0];
        let res_unsorted = fitted.approximate(&unsorted).unwrap();
        for (i, &xq) in unsorted.iter().enumerate() {
            let single = fitted.approximate(&[xq]).unwrap()[0];
            assert_close(res_unsorted[i], single, 1e-12, "unsorted xi consistency");
        }

        // Direct NdSpline::approximate handles NaN without panicking and preserves +Inf piece ordering
        let special = vec![f64::NEG_INFINITY, f64::NAN, f64::INFINITY];
        let special_res = sp.approximate(ArrayView1::from(&special));
        assert!(special_res[[0, 1]].is_nan());
    }

    #[test]
    fn test_validation_errors() {
        // Too few points
        assert!(
            CubicSmoothingSpline::new(&[1.0_f64], &[2.0_f64])
                .build()
                .is_err()
        );

        // Non-monotonic / duplicate x
        assert!(
            CubicSmoothingSpline::new(&[1.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[1.0_f64, 3.0, 2.0], &[1.0, 2.0, 3.0])
                .build()
                .is_err()
        );

        // NaN / Inf in x, y, weights, smooth, xi
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, f64::NAN, 2.0], &[1.0, 2.0, 3.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[f64::NEG_INFINITY, 0.0, 2.0], &[1.0, 2.0, 3.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, f64::NAN, 3.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_smooth(f64::NAN)
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_smooth(1.5)
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_smooth(-0.1)
                .build()
                .is_err()
        );

        // Weights <= 0 or NaN or wrong length
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, 0.0, 1.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, -1.0, 1.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, f64::NAN, 1.0])
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, 1.0])
                .build()
                .is_err()
        );

        // Axis out of bounds & shape mismatch
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_axis(Axis(1))
                .build()
                .is_err()
        );
        assert!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0])
                .build()
                .is_err()
        );

        // Extremely small f32 spacing that would overflow (1/dx)^2
        assert!(
            CubicSmoothingSpline::new(&[0.0_f32, 1e-25, 1.0], &[1.0_f32, 2.0, 3.0])
                .build()
                .is_err()
        );

        // Approximate before build mentions `build`, not `make`
        let unbuilt = CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0]);
        let err = unbuilt.approximate(&[0.5]).unwrap_err();
        assert!(
            err.to_string().contains("build"),
            "unexpected error message: {err}"
        );

        // Non-finite xi rejected on CubicSmoothingSpline::approximate
        let built = unbuilt.build().unwrap();
        assert!(built.approximate(&[f64::NAN]).is_err());
        assert!(built.approximate(&[f64::INFINITY]).is_err());
        let empty: [f64; 0] = [];
        assert!(built.approximate(&empty).is_err());

        // NdSpline::try_new validation
        let breaks_short = Array1::from_vec(vec![1.0_f64]);
        let coeffs_ok = Array2::zeros((1, 4));
        assert!(NdSpline::try_new(breaks_short.view(), coeffs_ok.clone()).is_err());

        let breaks_ok = Array1::from_vec(vec![0.0_f64, 1.0, 2.0]);
        let coeffs_bad_cols = Array2::zeros((1, 5));
        assert!(NdSpline::try_new(breaks_ok.view(), coeffs_bad_cols).is_err());
    }
}
