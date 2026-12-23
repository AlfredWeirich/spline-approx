//! Tensor-product natural cubic smoothing splines on 2-D surfaces and N-D rectilinear grids.
//!
//! This module provides:
//! - [`GridCubicSmoothingSpline`]: a builder for fitting weighted or unweighted tensor-product
//!   natural cubic smoothing splines on regular rectilinear grids of arbitrary dimensionality
//!   (`2-D` surfaces `z = S(x, y)`, `3-D` volumes `v = S(x, y, z)`, or general `N-D` tensors),
//! - [`GridSpline`]: an owned, lifetime-free (`Send + Sync + 'static`) tensor-product
//!   piecewise-polynomial representation supporting fast grid evaluation, zero-allocation point
//!   queries ([`GridSpline::eval_point`], [`GridSpline::eval_point_nd`]), exact partial
//!   derivatives ([`GridSpline::differentiate_axis`], [`GridSpline::differentiate_axis_n`]),
//!   axis antiderivatives ([`GridSpline::antiderivative_axis`]), and exact box integration
//!   ([`GridSpline::integrate`], [`GridSpline::integrate_2d`]).

use ndarray::{
    ArcArray1, Array, Array2, ArrayView, ArrayView1, AsArray, Axis, Dimension, Ix1, Ix2,
};
use num_traits::MulAdd;

use crate::error::{Result, SplineError};
use crate::smoothing::{
    CubicSmoothingSpline, dim_from_vec, from_2d_owned, to_2d, validate_smooth_value,
};
use crate::spline::{
    antiderivative_pp_matrix, differentiate_pp_matrix_n, eval_pp_matrix, find_piece,
    integrate_pp_matrix, validate_data_sites, validate_eval_sites,
};
use crate::traits::Real;

/// Owned, lifetime-free tensor-product piecewise-polynomial spline on an N-D rectilinear grid.
///
/// For an `ndim`-dimensional grid with per-axis polynomial `orders[k]` (e.g. `4` for cubic) and
/// `pieces[k] = breaks[k].len() - 1` intervals, `coeffs` has shape
/// `(orders[0] * pieces[0], ..., orders[ndim - 1] * pieces[ndim - 1])`.
#[derive(Debug, Clone, PartialEq)]
pub struct GridSpline<T: Real, D: Dimension> {
    ndim: usize,
    orders: Vec<usize>,
    pieces: Vec<usize>,
    breaks: Vec<ArcArray1<T>>,
    coeffs: Array<T, D>,
}

impl<T: Real, D: Dimension> GridSpline<T, D> {
    /// Constructs a validated tensor-product [`GridSpline`] from per-axis breakpoints and an N-D
    /// coefficient tensor.
    ///
    /// # Arguments
    /// - `breaks`: iterable of `ndim` strictly increasing finite 1-D breakpoint vectors
    ///   (`breaks[k].len() >= 2`).
    /// - `coeffs`: dense N-D tensor whose length along axis `k` is a positive multiple of
    ///   `breaks[k].len() - 1`.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::ZeroDimensionalData`] if `coeffs` is 0-D,
    /// - [`SplineError::EmptyData`] if `coeffs` contains zero elements,
    /// - [`SplineError::DimensionMismatch`] if the number of breakpoint vectors does not match
    ///   `coeffs.ndim()`,
    /// - [`SplineError::TooFewPoints`], [`SplineError::NonFiniteInput`],
    ///   [`SplineError::NonMonotonicSites`], or [`SplineError::InvalidSiteSpacing`] if any
    ///   breakpoint vector or `coeffs` entry is invalid,
    /// - [`SplineError::InvalidCoefficients`] if `coeffs.len_of(Axis(k))` is `0` or not a multiple
    ///   of `pieces[k]`.
    pub fn try_new<'a, I, B>(breaks: I, coeffs: Array<T, D>) -> Result<Self>
    where
        T: 'a,
        I: IntoIterator<Item = B>,
        B: AsArray<'a, T, Ix1>,
    {
        let ndim = coeffs.ndim();
        if ndim == 0 {
            return Err(SplineError::ZeroDimensionalData);
        }
        if coeffs.is_empty() {
            return Err(SplineError::EmptyData { field: "coeffs" });
        }
        if !coeffs.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "coeffs" });
        }

        let break_views: Vec<ArrayView1<'a, T>> = breaks.into_iter().map(Into::into).collect();
        if break_views.len() != ndim {
            return Err(SplineError::DimensionMismatch {
                expected: ndim,
                actual: break_views.len(),
                context: "grid breaks vs coeffs dimensions",
            });
        }

        let mut shared_breaks = Vec::with_capacity(ndim);
        let mut orders = Vec::with_capacity(ndim);
        let mut pieces = Vec::with_capacity(ndim);

        for (ax, &bv) in break_views.iter().enumerate() {
            if bv.len() < 2 {
                return Err(SplineError::TooFewPoints {
                    actual: bv.len(),
                    minimum: 2,
                });
            }
            validate_data_sites(bv)?;

            let p_ax = bv.len() - 1;
            let len_ax = coeffs.len_of(Axis(ax));
            if len_ax == 0 || !len_ax.is_multiple_of(p_ax) {
                return Err(SplineError::InvalidCoefficients {
                    cols: len_ax,
                    pieces: p_ax,
                });
            }

            shared_breaks.push(bv.to_owned().into_shared());
            orders.push(len_ax / p_ax);
            pieces.push(p_ax);
        }

        Ok(Self {
            ndim,
            orders,
            pieces,
            breaks: shared_breaks,
            coeffs,
        })
    }

    /// Constructs a validated tensor-product [`GridSpline`] from per-axis breakpoints and
    /// coefficients.
    ///
    /// This constructor never panics; it validates all inputs and delegates to [`Self::try_new`].
    ///
    /// # Errors
    /// Returns a [`SplineError`] under the same conditions as [`Self::try_new`].
    pub fn new<'a, I, B>(breaks: I, coeffs: Array<T, D>) -> Result<Self>
    where
        T: 'a,
        I: IntoIterator<Item = B>,
        B: AsArray<'a, T, Ix1>,
    {
        Self::try_new(breaks, coeffs)
    }

    /// Internal constructor used when invariants have already been established during fitting.
    pub(crate) fn from_parts_unchecked(
        orders: Vec<usize>,
        pieces: Vec<usize>,
        breaks: Vec<ArcArray1<T>>,
        coeffs: Array<T, D>,
    ) -> Self {
        Self {
            ndim: coeffs.ndim(),
            orders,
            pieces,
            breaks,
            coeffs,
        }
    }

    /// Returns the number of grid axes (`coeffs.ndim()`).
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// Returns the polynomial orders per axis (e.g. `&[4, 4]` for a bicubic surface).
    #[must_use]
    pub fn orders(&self) -> &[usize] {
        &self.orders
    }

    /// Returns the number of polynomial pieces (`breaks[k].len() - 1`) per axis.
    #[must_use]
    pub fn pieces(&self) -> &[usize] {
        &self.pieces
    }

    /// Returns read-only views of the breakpoint vectors for all axes.
    #[must_use]
    pub fn breaks(&self) -> Vec<ArrayView1<'_, T>> {
        self.breaks.iter().map(|b| b.view()).collect()
    }

    /// Returns a read-only view of the breakpoint grid along a single `axis`.
    ///
    /// # Errors
    /// Returns [`SplineError::AxisOutOfBounds`] if `axis.index() >= self.ndim()`.
    pub fn axis_breaks(&self, axis: Axis) -> Result<ArrayView1<'_, T>> {
        self.breaks
            .get(axis.0)
            .map(|b| b.view())
            .ok_or(SplineError::AxisOutOfBounds {
                axis: axis.0,
                ndim: self.ndim,
            })
    }

    /// Returns a read-only view of the tensor-product PP coefficient array.
    #[must_use]
    pub fn coeffs(&self) -> ArrayView<'_, T, D> {
        self.coeffs.view()
    }

    /// Returns the exact partial derivative spline `∂S / ∂x_{axis}` along the specified grid `axis`.
    ///
    /// Shares all per-axis breakpoint buffers in `O(1)` and lowers `orders[axis]` by `1`
    /// (clamped to `1` with zero coefficients for constant axes).
    ///
    /// # Errors
    /// Returns [`SplineError::AxisOutOfBounds`] if `axis.index() >= self.ndim()`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::{Array1, Array2, Axis};
    /// use spline_approx::GridCubicSmoothingSpline;
    ///
    /// let x = Array1::linspace(0.0_f64, 2.0, 6);
    /// let y = Array1::linspace(0.0_f64, 3.0, 7);
    /// // z(x, y) = 2*x + 5*y
    /// let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| 2.0 * x[i] + 5.0 * y[j]);
    ///
    /// let spline = GridCubicSmoothingSpline::new([&x, &y], &z)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// let dz_dx = spline.differentiate_axis(Axis(0))?;
    /// let dz_dy = spline.differentiate_axis(Axis(1))?;
    /// assert!((dz_dx.eval_point(1.0, 1.5)? - 2.0).abs() < 1e-11);
    /// assert!((dz_dy.eval_point(1.0, 1.5)? - 5.0).abs() < 1e-11);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn differentiate_axis(&self, axis: Axis) -> Result<Self> {
        self.differentiate_axis_n(axis, 1)
    }

    /// Returns the `n`-th partial derivative spline `∂^n S / ∂x_{axis}^n` along the specified grid
    /// `axis` (`n = 0` returns a clone).
    ///
    /// Shares all per-axis breakpoint buffers in `O(1)` and lowers `orders[axis]` by `n`. Once
    /// `n >= orders[axis]`, the result has order `1` along `axis` with identically zero
    /// coefficients.
    ///
    /// # Errors
    /// Returns [`SplineError::AxisOutOfBounds`] if `axis.index() >= self.ndim()`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::{Array1, Array2, Axis};
    /// use spline_approx::GridCubicSmoothingSpline;
    ///
    /// let x = Array1::linspace(0.0_f64, 2.0, 6);
    /// let y = Array1::linspace(0.0_f64, 3.0, 7);
    /// // z(x, y) = 3*x^2 + 2*y
    /// let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| 3.0 * x[i] * x[i] + 2.0 * y[j]);
    ///
    /// let spline = GridCubicSmoothingSpline::new([&x, &y], &z)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// let d2z_dx2 = spline.differentiate_axis_n(Axis(0), 2)?;
    /// assert_eq!(d2z_dx2.orders(), &[2, 4]);
    /// let d4z_dx4 = spline.differentiate_axis_n(Axis(0), 4)?;
    /// assert!((d4z_dx4.eval_point(1.0, 1.5)?).abs() < 1e-12);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn differentiate_axis_n(&self, axis: Axis, n: usize) -> Result<Self> {
        if axis.0 >= self.ndim {
            return Err(SplineError::AxisOutOfBounds {
                axis: axis.0,
                ndim: self.ndim,
            });
        }
        if n == 0 {
            return Ok(self.clone());
        }

        let order_ax = self.orders[axis.0];
        let pieces_ax = self.pieces[axis.0];

        let mat_2d = to_2d(self.coeffs.view(), axis)?;
        let (new_order, dc_2d) = differentiate_pp_matrix_n(order_ax, pieces_ax, mat_2d.view(), n);

        let mut target_shape = self.coeffs.shape().to_vec();
        if let Some(slot) = target_shape.get_mut(axis.0) {
            *slot = new_order * pieces_ax;
        }
        let dc_nd = from_2d_owned(dc_2d, dim_from_vec::<D>(self.ndim, target_shape), axis)?;

        let mut new_orders = self.orders.clone();
        if let Some(slot) = new_orders.get_mut(axis.0) {
            *slot = new_order;
        }

        Ok(Self::from_parts_unchecked(
            new_orders,
            self.pieces.clone(),
            self.breaks.clone(),
            dc_nd,
        ))
    }

    /// Returns the partial antiderivative spline along `axis`, normalised to `0` at
    /// `breaks[axis][0]`:
    ///
    /// `F(..., x_{axis}, ...) = ∫_{breaks[axis][0]}^{x_{axis}} S(..., t, ...) dt`.
    ///
    /// Shares all per-axis breakpoint buffers in `O(1)` and raises `orders[axis]` by `1`.
    /// Differentiating the result back along the same `axis` recovers `self`.
    ///
    /// # Errors
    /// Returns [`SplineError::AxisOutOfBounds`] if `axis.index() >= self.ndim()`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::{Array1, Array2, Axis};
    /// use spline_approx::GridCubicSmoothingSpline;
    ///
    /// let x = Array1::linspace(0.0_f64, 2.0, 5);
    /// let y = Array1::linspace(0.0_f64, 3.0, 5);
    /// // z(x, y) = 2*x + y  =>  ∫_0^x z(t, y) dt = x^2 + x*y
    /// let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| 2.0 * x[i] + y[j]);
    ///
    /// let spline = GridCubicSmoothingSpline::new([&x, &y], &z)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// let fx = spline.antiderivative_axis(Axis(0))?;
    /// assert_eq!(fx.orders(), &[5, 4]);
    /// assert!((fx.eval_point(2.0, 1.5)? - (4.0 + 3.0)).abs() < 1e-11);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn antiderivative_axis(&self, axis: Axis) -> Result<Self> {
        if axis.0 >= self.ndim {
            return Err(SplineError::AxisOutOfBounds {
                axis: axis.0,
                ndim: self.ndim,
            });
        }

        let order_ax = self.orders[axis.0];
        let pieces_ax = self.pieces[axis.0];
        let breaks_ax = self.breaks[axis.0].view();

        let mat_2d = to_2d(self.coeffs.view(), axis)?;
        let (new_order, ac_2d) =
            antiderivative_pp_matrix(breaks_ax, order_ax, pieces_ax, mat_2d.view());

        let mut target_shape = self.coeffs.shape().to_vec();
        if let Some(slot) = target_shape.get_mut(axis.0) {
            *slot = new_order * pieces_ax;
        }
        let ac_nd = from_2d_owned(ac_2d, dim_from_vec::<D>(self.ndim, target_shape), axis)?;

        let mut new_orders = self.orders.clone();
        if let Some(slot) = new_orders.get_mut(axis.0) {
            *slot = new_order;
        }

        Ok(Self::from_parts_unchecked(
            new_orders,
            self.pieces.clone(),
            self.breaks.clone(),
            ac_nd,
        ))
    }

    /// Computes the exact N-D definite box integral
    /// `∫_{a_0}^{b_0} ... ∫_{a_{d-1}}^{b_{d-1}} S(x_0, ..., x_{d-1}) dx_0 ... dx_{d-1}`.
    ///
    /// Exploits the tensor-product structure by contracting one axis at a time without constructing
    /// an intermediate antiderivative tensor. Bounds may lie outside the breakpoint range (boundary
    /// pieces are extrapolated) and reversed bounds (`a_k > b_k`) negate the sign accordingly.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::DimensionMismatch`] if `bounds.len() != self.ndim()`,
    /// - [`SplineError::NonFiniteInput`] if any lower bound `a` or upper bound `b` is non-finite.
    ///
    /// # Examples
    /// ```
    /// use ndarray::{Array1, Array2};
    /// use spline_approx::GridCubicSmoothingSpline;
    ///
    /// let x = Array1::linspace(0.0_f64, 2.0, 5);
    /// let y = Array1::linspace(0.0_f64, 3.0, 6);
    /// // z(x, y) = 2*x + y  =>  ∫_0^2 ∫_0^3 (2x + y) dy dx = 12 + 9 = 21
    /// let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| 2.0 * x[i] + y[j]);
    ///
    /// let spline = GridCubicSmoothingSpline::new([&x, &y], &z)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// let vol = spline.integrate(&[(0.0, 2.0), (0.0, 3.0)])?;
    /// assert!((vol - 21.0).abs() < 1e-11);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn integrate(&self, bounds: &[(T, T)]) -> Result<T> {
        if self.ndim == 0 {
            return Err(SplineError::ZeroDimensionalData);
        }
        if bounds.len() != self.ndim {
            return Err(SplineError::DimensionMismatch {
                expected: self.ndim,
                actual: bounds.len(),
                context: "grid integration bounds vs spline dimensions",
            });
        }
        for &(a, b) in bounds {
            if !a.is_finite() {
                return Err(SplineError::NonFiniteInput { field: "a" });
            }
            if !b.is_finite() {
                return Err(SplineError::NonFiniteInput { field: "b" });
            }
        }
        if self.orders.contains(&0) || self.pieces.contains(&0) {
            return Ok(T::zero());
        }

        // Contract from the trailing C-contiguous axis down to axis 0 so each subsequent step
        // views the 1-D result as a zero-copy 2-D matrix without permuting.
        let last_ax = self.ndim - 1;
        let mat_2d = to_2d(self.coeffs.view(), Axis(last_ax))?;
        let (a_last, b_last) = bounds[last_ax];
        let mut current = integrate_pp_matrix(
            self.breaks[last_ax].view(),
            self.orders[last_ax],
            self.pieces[last_ax],
            mat_2d.view(),
            a_last,
            b_last,
        );

        for ax in (0..last_ax).rev() {
            let cols = self.orders[ax] * self.pieces[ax];
            let rows = current.len() / cols;
            let view_2d = current
                .view()
                .into_shape_with_order((rows, cols))
                .map_err(|source| SplineError::ReshapeTo2d {
                    input_shape: vec![current.len()],
                    output_shape: vec![rows, cols],
                    axis: ax,
                    source,
                })?;
            let (a, b) = bounds[ax];
            current = integrate_pp_matrix(
                self.breaks[ax].view(),
                self.orders[ax],
                self.pieces[ax],
                view_2d,
                a,
                b,
            );
        }

        current
            .first()
            .copied()
            .ok_or(SplineError::ZeroDimensionalData)
    }

    /// Evaluates the N-D tensor-product spline at a single coordinate point `coords`.
    ///
    /// Performs zero heap allocations for fixed-dimensional arrays (`Ix1`..`Ix6`) with up to 8
    /// axes. Points outside the breakpoint box are extrapolated using the boundary pieces.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::DimensionMismatch`] if `coords.len() != self.ndim()`,
    /// - [`SplineError::NonFiniteInput`] if any coordinate is `NaN` or `±Inf`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::{Array1, Array3};
    /// use spline_approx::GridCubicSmoothingSpline;
    ///
    /// let x = Array1::linspace(0.0_f64, 2.0, 4);
    /// let y = Array1::linspace(0.0_f64, 2.0, 4);
    /// let z = Array1::linspace(0.0_f64, 2.0, 4);
    /// let v = Array3::from_shape_fn((4, 4, 4), |(i, j, k)| x[i] + 2.0 * y[j] + 3.0 * z[k]);
    ///
    /// let vol = GridCubicSmoothingSpline::new([&x, &y, &z], &v)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// let val = vol.eval_point_nd(&[0.5, 1.0, 1.5])?;
    /// assert!((val - (0.5 + 2.0 + 4.5)).abs() < 1e-11);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn eval_point_nd(&self, coords: &[T]) -> Result<T> {
        if self.ndim == 0 {
            return Err(SplineError::ZeroDimensionalData);
        }
        if coords.len() != self.ndim {
            return Err(SplineError::DimensionMismatch {
                expected: self.ndim,
                actual: coords.len(),
                context: "grid point coordinates vs spline dimensions",
            });
        }
        if !coords.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "xi" });
        }
        if self.orders.contains(&0) || self.pieces.contains(&0) {
            return Ok(T::zero());
        }

        const STACK_AXES: usize = 8;
        let mut idx = D::zeros(self.ndim);

        if self.ndim <= STACK_AXES {
            let mut piece_buf = [0usize; STACK_AXES];
            let mut t_buf = [T::zero(); STACK_AXES];
            for ax in 0..self.ndim {
                let b = self.breaks[ax].view();
                let p = find_piece(b, self.pieces[ax], coords[ax]);
                piece_buf[ax] = p;
                t_buf[ax] = coords[ax] - b[p];
            }
            Ok(eval_grid_point_recursive(
                &self.coeffs.view(),
                &self.orders,
                &self.pieces,
                &piece_buf[..self.ndim],
                &t_buf[..self.ndim],
                0,
                &mut idx,
            ))
        } else {
            let mut piece_buf = Vec::with_capacity(self.ndim);
            let mut t_buf = Vec::with_capacity(self.ndim);
            for ax in 0..self.ndim {
                let b = self.breaks[ax].view();
                let p = find_piece(b, self.pieces[ax], coords[ax]);
                piece_buf.push(p);
                t_buf.push(coords[ax] - b[p]);
            }
            Ok(eval_grid_point_recursive(
                &self.coeffs.view(),
                &self.orders,
                &self.pieces,
                &piece_buf,
                &t_buf,
                0,
                &mut idx,
            ))
        }
    }

    /// Evaluates the tensor-product spline on the rectilinear Cartesian grid formed by `xi`.
    ///
    /// For query coordinate vectors `[xi_0, xi_1, ..., xi_{ndim - 1}]`, returns an owned
    /// `Array<T, D>` of shape `(xi_0.len(), xi_1.len(), ..., xi_{ndim - 1}.len())`.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::DimensionMismatch`] if the number of query vectors in `xi` does not match
    ///   `self.ndim()`,
    /// - [`SplineError::EmptyEvaluationSites`] if any `xi_k` is empty,
    /// - [`SplineError::NonFiniteInput`] if any `xi_k` contains `NaN` or `±Inf`.
    pub fn approximate<'xi, I, X>(&self, xi: I) -> Result<Array<T, D>>
    where
        T: 'xi,
        I: IntoIterator<Item = X>,
        X: AsArray<'xi, T, Ix1>,
    {
        let xi_views: Vec<ArrayView1<'xi, T>> = xi.into_iter().map(Into::into).collect();
        self.eval_grid_views(&xi_views)
    }

    /// Internal rectilinear grid evaluator operating on pre-collected 1-D views.
    pub(crate) fn eval_grid_views(&self, xi_views: &[ArrayView1<'_, T>]) -> Result<Array<T, D>> {
        if xi_views.len() != self.ndim {
            return Err(SplineError::DimensionMismatch {
                expected: self.ndim,
                actual: xi_views.len(),
                context: "grid evaluation axes xi vs spline dimensions",
            });
        }

        for &xv in xi_views {
            validate_eval_sites(xv)?;
        }

        // Start from the trailing C-contiguous axis (`ndim - 1`) so the initial `to_2d` view on
        // the largest tensor `self.coeffs` is zero-copy.
        let mut current: Option<Array<T, D>> = None;

        for ax in (0..self.ndim).rev() {
            let axis = Axis(ax);
            let order_ax = self.orders[ax];
            let pieces_ax = self.pieces[ax];
            let breaks_ax = self.breaks[ax].view();
            let xi_ax = xi_views[ax];

            let (eval_2d, mut shape_vec) = match &current {
                None => {
                    let mat_2d = to_2d(self.coeffs.view(), axis)?;
                    let ev = eval_pp_matrix(breaks_ax, order_ax, pieces_ax, mat_2d.view(), xi_ax);
                    (ev, self.coeffs.shape().to_vec())
                }
                Some(arr) => {
                    let mat_2d = to_2d(arr.view(), axis)?;
                    let ev = eval_pp_matrix(breaks_ax, order_ax, pieces_ax, mat_2d.view(), xi_ax);
                    (ev, arr.shape().to_vec())
                }
            };

            if let Some(slot) = shape_vec.get_mut(ax) {
                *slot = xi_ax.len();
            }
            let next_arr = from_2d_owned(eval_2d, dim_from_vec::<D>(self.ndim, shape_vec), axis)?;
            current = Some(next_arr);
        }

        current.ok_or(SplineError::ZeroDimensionalData)
    }
}

impl<T: Real> GridSpline<T, Ix2> {
    /// Evaluates a 2-D surface spline on the Cartesian product grid `xi0 × xi1`, returning an
    /// [`Array2<T>`] of shape `(xi0.len(), xi1.len())`.
    ///
    /// Unlike [`GridSpline::approximate`], `xi0` and `xi1` may have distinct Rust container types
    /// (for example `&Vec<f64>` and `&Array1<f64>`).
    ///
    /// # Errors
    /// Returns [`SplineError::EmptyEvaluationSites`] if either axis is empty or
    /// [`SplineError::NonFiniteInput`] if either axis contains `NaN` or `±Inf`.
    pub fn eval_2d<'x0, 'x1, X0, X1>(&self, xi0: X0, xi1: X1) -> Result<Array2<T>>
    where
        T: 'x0 + 'x1,
        X0: AsArray<'x0, T, Ix1>,
        X1: AsArray<'x1, T, Ix1>,
    {
        let v0 = xi0.into();
        let v1 = xi1.into();
        self.eval_grid_views(&[v0, v1])
    }

    /// Evaluates a 2-D surface spline at a single coordinate pair `(x0, x1)` with zero heap
    /// allocations.
    ///
    /// # Errors
    /// Returns [`SplineError::NonFiniteInput`] if `x0` or `x1` is `NaN` or `±Inf`.
    pub fn eval_point(&self, x0: T, x1: T) -> Result<T> {
        if !x0.is_finite() || !x1.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "xi" });
        }

        let order0 = self.orders[0];
        let order1 = self.orders[1];
        let pieces0 = self.pieces[0];
        let pieces1 = self.pieces[1];

        if order0 == 0 || order1 == 0 || pieces0 == 0 || pieces1 == 0 {
            return Ok(T::zero());
        }

        let b0 = self.breaks[0].view();
        let b1 = self.breaks[1].view();
        let i0 = find_piece(b0, pieces0, x0);
        let i1 = find_piece(b1, pieces1, x1);

        let t0 = x0 - b0[i0];
        let t1 = x1 - b1[i1];

        let mut acc0 = T::zero();
        for r0 in 0..order0 {
            let row = r0 * pieces0 + i0;
            let mut acc1 = self.coeffs[[row, i1]];
            for r1 in 1..order1 {
                acc1 = MulAdd::mul_add(acc1, t1, self.coeffs[[row, r1 * pieces1 + i1]]);
            }
            acc0 = if r0 == 0 {
                acc1
            } else {
                MulAdd::mul_add(acc0, t0, acc1)
            };
        }

        Ok(acc0)
    }

    /// Computes the exact 2-D definite integral `∫_{x0.0}^{x0.1} ∫_{x1.0}^{x1.1} S(x, y) dy dx`.
    ///
    /// Convenience wrapper around [`GridSpline::integrate`] for 2-D surface splines.
    ///
    /// # Errors
    /// Returns [`SplineError::NonFiniteInput`] if any bound is `NaN` or `±Inf`.
    pub fn integrate_2d(&self, x0_bounds: (T, T), x1_bounds: (T, T)) -> Result<T> {
        self.integrate(&[x0_bounds, x1_bounds])
    }
}

/// Recursive N-D Horner evaluator over `coeffs` for a single coordinate point.
fn eval_grid_point_recursive<T: Real, D: Dimension>(
    coeffs: &ArrayView<'_, T, D>,
    orders: &[usize],
    pieces: &[usize],
    piece_idx: &[usize],
    local_t: &[T],
    ax: usize,
    idx: &mut D,
) -> T {
    let order = orders[ax];
    let n_pieces = pieces[ax];
    let piece = piece_idx[ax];
    let t = local_t[ax];
    let is_last = ax + 1 == orders.len();

    let mut acc = T::zero();
    for r in 0..order {
        idx[ax] = r * n_pieces + piece;
        let val = if is_last {
            coeffs.get(idx.clone()).copied().unwrap_or_else(T::zero)
        } else {
            eval_grid_point_recursive(coeffs, orders, pieces, piece_idx, local_t, ax + 1, idx)
        };
        acc = if r == 0 {
            val
        } else {
            MulAdd::mul_add(acc, t, val)
        };
    }
    acc
}

/// Internal smoothing parameter configuration for [`GridCubicSmoothingSpline`].
#[derive(Debug, Clone)]
enum GridSmoothConfig<T> {
    /// Estimate smoothing automatically per axis using the `csaps` trace-ratio heuristic.
    Auto,
    /// Apply the same smoothing parameter `p` in `[0, 1]` to every grid axis.
    Uniform(T),
    /// Per-axis optional smoothing parameters (`None` selects auto-smoothing on that axis).
    PerAxis(Vec<Option<T>>),
}

/// Builder and evaluator for tensor-product natural cubic smoothing splines over 2-D surfaces and
/// N-D rectilinear grids.
///
/// Given `ndim` strictly increasing 1-D coordinate vectors `x = [x_0, ..., x_{ndim - 1}]` and an
/// `ndim`-dimensional sample array `y` of shape `(x_0.len(), ..., x_{ndim - 1}.len())`,
/// `GridCubicSmoothingSpline` fits separable 1-D natural cubic smoothing splines sequentially
/// along every grid axis to assemble an owned [`GridSpline<T, D>`].
///
/// # Examples
/// ```
/// use ndarray::{Array1, Array2};
/// use spline_approx::GridCubicSmoothingSpline;
///
/// let x = Array1::linspace(-2.0_f64, 2.0, 10);
/// let y = Array1::linspace(-2.0_f64, 2.0, 12);
/// let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
///     (-0.5 * (x[i] * x[i] + y[j] * y[j])).exp()
/// });
///
/// let spline = GridCubicSmoothingSpline::new([&x, &y], &z)
///     .with_smooth(0.9)
///     .fit()?;
///
/// let xi = Array1::linspace(-2.0_f64, 2.0, 25);
/// let yi = Array1::linspace(-2.0_f64, 2.0, 30);
/// let zi = spline.eval_2d(&xi, &yi)?;
/// assert_eq!(zi.shape(), &[25, 30]);
/// # Ok::<(), spline_approx::SplineError>(())
/// ```
#[derive(Debug, Clone)]
pub struct GridCubicSmoothingSpline<'a, T, D>
where
    T: Real,
    D: Dimension,
{
    x: Vec<ArrayView1<'a, T>>,
    y: ArrayView<'a, T, D>,
    all_weights: Option<Vec<ArrayView1<'a, T>>>,
    axis_weight_overrides: Vec<(Axis, ArrayView1<'a, T>)>,
    smooth_config: GridSmoothConfig<T>,
    axis_smooth_overrides: Vec<(Axis, T)>,
    resolved_smooth: Option<Vec<T>>,
    spline: Option<GridSpline<T, D>>,
}

impl<'a, T, D> GridCubicSmoothingSpline<'a, T, D>
where
    T: Real,
    D: Dimension,
{
    /// Creates a new tensor-product grid smoothing spline builder from per-axis coordinate vectors
    /// `x` and N-D sample array `y`.
    ///
    /// By default, all grid points have unit weight and each axis estimates its smoothing
    /// parameter automatically via the `csaps` trace-ratio heuristic.
    #[must_use]
    pub fn new<I, X, Y>(x: I, y: Y) -> Self
    where
        I: IntoIterator<Item = X>,
        X: AsArray<'a, T, Ix1>,
        Y: AsArray<'a, T, D>,
    {
        Self {
            x: x.into_iter().map(Into::into).collect(),
            y: y.into(),
            all_weights: None,
            axis_weight_overrides: Vec::new(),
            smooth_config: GridSmoothConfig::Auto,
            axis_smooth_overrides: Vec::new(),
            resolved_smooth: None,
            spline: None,
        }
    }

    /// Sets a uniform smoothing parameter `smooth` in `[0, 1]` across all grid axes.
    ///
    /// - `1.0` produces an exact tensor-product natural cubic interpolant (`S(x_0[i], ...) = y[i, ...]`).
    /// - `0.0` produces a multilinear least-squares hyperplane / bilinear regression surface.
    #[must_use]
    pub fn with_smooth(mut self, smooth: T) -> Self {
        self.invalidate();
        self.smooth_config = GridSmoothConfig::Uniform(smooth);
        self.axis_smooth_overrides.clear();
        self
    }

    /// Sets per-axis optional smoothing parameters (`None` selects automatic `csaps` smoothing on
    /// that axis).
    #[must_use]
    pub fn with_per_axis_smooth<I>(mut self, smooth: I) -> Self
    where
        I: IntoIterator<Item = Option<T>>,
    {
        self.invalidate();
        self.smooth_config = GridSmoothConfig::PerAxis(smooth.into_iter().collect());
        self.axis_smooth_overrides.clear();
        self
    }

    /// Overrides the smoothing parameter `smooth` in `[0, 1]` for a single grid `axis`, leaving
    /// other axes unchanged.
    #[must_use]
    pub fn with_axis_smooth(mut self, axis: Axis, smooth: T) -> Self {
        self.invalidate();
        self.axis_smooth_overrides.push((axis, smooth));
        self
    }

    /// Attaches strictly positive 1-D weight vectors `[w_0, ..., w_{ndim - 1}]` for all grid axes.
    #[must_use]
    pub fn with_weights<I, W>(mut self, weights: I) -> Self
    where
        I: IntoIterator<Item = W>,
        W: AsArray<'a, T, Ix1>,
    {
        self.invalidate();
        self.all_weights = Some(weights.into_iter().map(Into::into).collect());
        self.axis_weight_overrides.clear();
        self
    }

    /// Attaches strictly positive 1-D weights `w > 0` for a single grid `axis`, leaving other axes
    /// unweighted (or at their previously configured weights).
    #[must_use]
    pub fn with_axis_weights<W>(mut self, axis: Axis, weights: W) -> Self
    where
        W: AsArray<'a, T, Ix1>,
    {
        self.invalidate();
        self.axis_weight_overrides.push((axis, weights.into()));
        self
    }

    /// Validates all inputs, fits the tensor-product cubic smoothing spline, and stores the
    /// resulting [`GridSpline`].
    ///
    /// If you only need the owned [`GridSpline`], prefer [`fit`](Self::fit).
    ///
    /// # Errors
    /// Returns a [`SplineError`] if any coordinate axis, weight vector, smoothing parameter, or
    /// dimension is invalid, or if a linear system solve fails.
    pub fn build(mut self) -> Result<Self> {
        let (weights_per_axis, smooth_per_axis) = self.validate_and_resolve_params()?;
        self.build_grid_spline(&weights_per_axis, &smooth_per_axis)?;
        Ok(self)
    }

    /// Validates all inputs, fits the tensor-product cubic smoothing spline, and directly returns
    /// the owned, lifetime-free [`GridSpline<T, D>`].
    ///
    /// # Errors
    /// Returns a [`SplineError`] under the same conditions as [`build`](Self::build).
    pub fn fit(self) -> Result<GridSpline<T, D>> {
        self.build()?.try_into_spline()
    }

    /// Evaluates the fitted grid spline on the Cartesian product grid formed by `xi`.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet, or any
    /// evaluation validation error surfaced by [`GridSpline::approximate`].
    pub fn approximate<'xi, I, X>(&self, xi: I) -> Result<Array<T, D>>
    where
        T: 'xi,
        I: IntoIterator<Item = X>,
        X: AsArray<'xi, T, Ix1>,
    {
        self.try_spline()?.approximate(xi)
    }

    /// Borrows the fitted [`GridSpline`], or returns `None` if [`build`](Self::build) has not been
    /// called yet.
    #[must_use]
    pub fn spline(&self) -> Option<&GridSpline<T, D>> {
        self.spline.as_ref()
    }

    /// Borrows the fitted [`GridSpline`], or returns [`SplineError::NotBuilt`] if
    /// [`build`](Self::build) has not been called yet.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] when called on an unbuilt builder.
    pub fn try_spline(&self) -> Result<&GridSpline<T, D>> {
        self.spline.as_ref().ok_or(SplineError::NotBuilt)
    }

    /// Consumes the builder and returns the owned [`GridSpline`], if built.
    #[must_use]
    pub fn into_spline(self) -> Option<GridSpline<T, D>> {
        self.spline
    }

    /// Consumes the builder and returns the owned [`GridSpline`], or [`SplineError::NotBuilt`] if
    /// [`build`](Self::build) has not been called yet.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] when called on an unbuilt builder.
    pub fn try_into_spline(self) -> Result<GridSpline<T, D>> {
        self.spline.ok_or(SplineError::NotBuilt)
    }

    /// Returns the resolved per-axis smoothing parameters in `[0, 1]` once [`build`](Self::build)
    /// has succeeded.
    #[must_use]
    pub fn smooth(&self) -> Option<&[T]> {
        self.resolved_smooth.as_deref()
    }

    /// Returns the resolved per-axis smoothing parameters in `[0, 1]`, or
    /// [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] when called on an unbuilt builder.
    pub fn try_smooth(&self) -> Result<&[T]> {
        self.resolved_smooth.as_deref().ok_or(SplineError::NotBuilt)
    }

    /// Clears cached build outputs when configuration changes.
    fn invalidate(&mut self) {
        self.spline = None;
        self.resolved_smooth = None;
    }

    /// Validates `x`, `y`, weights, and smoothing parameters, returning per-axis resolved inputs.
    #[allow(clippy::type_complexity)]
    fn validate_and_resolve_params(
        &self,
    ) -> Result<(Vec<Option<ArrayView1<'a, T>>>, Vec<Option<T>>)> {
        let ndim = self.y.ndim();
        if ndim == 0 {
            return Err(SplineError::ZeroDimensionalData);
        }
        if self.y.is_empty() {
            return Err(SplineError::EmptyData { field: "y" });
        }
        if !self.y.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "y" });
        }

        if self.x.len() != ndim {
            return Err(SplineError::DimensionMismatch {
                expected: ndim,
                actual: self.x.len(),
                context: "grid axes x vs y dimensions",
            });
        }

        for (ax, &xk) in self.x.iter().enumerate() {
            if xk.len() < 2 {
                return Err(SplineError::TooFewPoints {
                    actual: xk.len(),
                    minimum: 2,
                });
            }
            validate_data_sites(xk)?;

            let y_len = self.y.len_of(Axis(ax));
            if xk.len() != y_len {
                return Err(SplineError::DimensionMismatch {
                    expected: xk.len(),
                    actual: y_len,
                    context: "y along grid axis vs x",
                });
            }
        }

        // Resolve per-axis weights.
        let mut weights_per_axis: Vec<Option<ArrayView1<'a, T>>> = match &self.all_weights {
            None => vec![None; ndim],
            Some(list) => {
                if list.len() != ndim {
                    return Err(SplineError::DimensionMismatch {
                        expected: ndim,
                        actual: list.len(),
                        context: "grid weights vs y dimensions",
                    });
                }
                list.iter().copied().map(Some).collect()
            }
        };

        for &(axis, w_view) in &self.axis_weight_overrides {
            let Some(slot) = weights_per_axis.get_mut(axis.0) else {
                return Err(SplineError::AxisOutOfBounds { axis: axis.0, ndim });
            };
            *slot = Some(w_view);
        }

        for (ax, maybe_w) in weights_per_axis.iter().enumerate() {
            if let Some(w) = maybe_w {
                let expected = self.x[ax].len();
                if w.len() != expected {
                    return Err(SplineError::DimensionMismatch {
                        expected,
                        actual: w.len(),
                        context: "axis weights vs x",
                    });
                }
                if w.iter()
                    .any(|&wi| !wi.is_finite() || wi <= T::zero() || !(T::one() / wi).is_finite())
                {
                    return Err(SplineError::InvalidWeight);
                }
            }
        }

        // Resolve per-axis smoothing parameters.
        let mut smooth_per_axis: Vec<Option<T>> = match &self.smooth_config {
            GridSmoothConfig::Auto => vec![None; ndim],
            GridSmoothConfig::Uniform(p) => {
                validate_smooth_value(*p)?;
                vec![Some(*p); ndim]
            }
            GridSmoothConfig::PerAxis(list) => {
                if list.len() != ndim {
                    return Err(SplineError::DimensionMismatch {
                        expected: ndim,
                        actual: list.len(),
                        context: "per-axis smooth vs y dimensions",
                    });
                }
                for &maybe_p in list {
                    if let Some(p) = maybe_p {
                        validate_smooth_value(p)?;
                    }
                }
                list.clone()
            }
        };

        for &(axis, p) in &self.axis_smooth_overrides {
            let Some(slot) = smooth_per_axis.get_mut(axis.0) else {
                return Err(SplineError::AxisOutOfBounds { axis: axis.0, ndim });
            };
            validate_smooth_value(p)?;
            *slot = Some(p);
        }

        Ok((weights_per_axis, smooth_per_axis))
    }

    /// Sequentially fits 1-D smoothing splines along each axis `0..ndim` to build the tensor-product
    /// PP coefficient tensor.
    fn build_grid_spline(
        &mut self,
        weights_per_axis: &[Option<ArrayView1<'a, T>>],
        smooth_per_axis: &[Option<T>],
    ) -> Result<()> {
        let ndim = self.y.ndim();
        let mut coeffs: Array<T, D> = self.y.to_owned();

        let mut breaks = Vec::with_capacity(ndim);
        let mut orders = Vec::with_capacity(ndim);
        let mut pieces = Vec::with_capacity(ndim);
        let mut resolved_smooth = Vec::with_capacity(ndim);

        for ax in 0..ndim {
            let axis = Axis(ax);
            let xk = self.x[ax];

            let mut builder = CubicSmoothingSpline::new(xk, coeffs.view()).with_axis(axis);
            if let Some(wk) = weights_per_axis[ax] {
                builder = builder.with_weights(wk);
            }
            if let Some(pk) = smooth_per_axis[ax] {
                builder = builder.with_smooth(pk);
            }

            let fitted_1d = builder.build()?;
            let used_p = fitted_1d.try_smooth()?;
            let sp_1d = fitted_1d.try_into_spline()?;

            let order_ax = sp_1d.order();
            let pieces_ax = sp_1d.pieces();
            let coeffs_2d = sp_1d.into_coeffs();

            let mut next_shape = coeffs.shape().to_vec();
            if let Some(slot) = next_shape.get_mut(ax) {
                *slot = order_ax * pieces_ax;
            }
            coeffs = from_2d_owned(coeffs_2d, dim_from_vec::<D>(ndim, next_shape), axis)?;

            breaks.push(xk.to_owned().into_shared());
            orders.push(order_ax);
            pieces.push(pieces_ax);
            resolved_smooth.push(used_p);
        }

        self.resolved_smooth = Some(resolved_smooth);
        self.spline = Some(GridSpline::from_parts_unchecked(
            orders, pieces, breaks, coeffs,
        ));
        Ok(())
    }
}
