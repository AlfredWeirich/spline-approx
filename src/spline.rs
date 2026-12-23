//! Compact piecewise-polynomial spline representation (`PP-form`) and evaluation.

use std::cmp::Ordering;

use ndarray::{ArcArray1, Array1, Array2, ArrayView1, ArrayView2, AsArray, Ix1};
use num_traits::MulAdd;

use crate::error::{Result, SplineError};
use crate::traits::Real;

/// A piecewise-polynomial spline in 1-D with possibly multi-dimensional values.
///
/// `NdSpline<T>` owns its breakpoints (shared cheaply via [`ArcArray1`]) and polynomial
/// coefficient matrix, so it is `Send + Sync + 'static` and independent of the lifetime
/// of the original input arrays.
///
/// ### Coefficient Storage Layout
/// For `pieces = breaks.len() - 1` intervals and polynomial `order` (for example `4` for cubic),
/// `coeffs` has shape `(ndim, order * pieces)`. Columns are grouped by descending powers of the
/// local coordinate `t = x - breaks[i]` within piece `i`:
///
/// ```text
/// [p^(order-1) | p^(order-2) | ... | p^1 | p^0]   (each block has `pieces` columns)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NdSpline<T: Real> {
    ndim: usize,
    order: usize,
    pieces: usize,
    breaks: ArcArray1<T>,
    coeffs: Array2<T>,
}

impl<T: Real> NdSpline<T> {
    /// Constructs a validated [`NdSpline`] from breakpoints and a coefficient matrix.
    ///
    /// # Arguments
    /// - `breaks`: strictly increasing finite breakpoints `x_0 < x_1 < ... < x_N` (`N >= 1`).
    /// - `coeffs`: dense matrix of shape `(ndim, order * pieces)` with finite entries, where
    ///   `pieces = breaks.len() - 1` and `order >= 1`.
    ///
    /// # Errors
    /// Returns an error if:
    /// - `breaks` has fewer than 2 points ([`SplineError::TooFewPoints`]),
    /// - `breaks` or `coeffs` contain non-finite values ([`SplineError::NonFiniteInput`]),
    /// - `breaks` are not strictly increasing ([`SplineError::NonMonotonicSites`]) or have
    ///   unrepresentable spacing ([`SplineError::InvalidSiteSpacing`]),
    /// - `coeffs.nrows()` is `0` ([`SplineError::EmptyData`]),
    /// - `coeffs.ncols()` is `0` or not a multiple of `pieces` ([`SplineError::InvalidCoefficients`]).
    ///
    /// # Examples
    /// ```
    /// use ndarray::{array, Array2};
    /// use spline_approx::NdSpline;
    ///
    /// let breaks = array![0.0_f64, 1.0, 2.0];
    /// // Linear spline y = 2*x across 2 pieces: [slope | intercept]
    /// let coeffs = array![[2.0, 2.0, 0.0, 2.0]];
    /// let spline = NdSpline::try_new(&breaks, coeffs)?;
    /// let vals = spline.approximate(&array![0.5, 1.5]);
    /// assert!((vals[[0, 0]] - 1.0).abs() < 1e-12);
    /// assert!((vals[[0, 1]] - 3.0).abs() < 1e-12);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn try_new<'a, B>(breaks: B, coeffs: Array2<T>) -> Result<Self>
    where
        T: 'a,
        B: AsArray<'a, T, Ix1>,
    {
        let breaks_view = breaks.into();
        if breaks_view.len() < 2 {
            return Err(SplineError::TooFewPoints {
                actual: breaks_view.len(),
                minimum: 2,
            });
        }
        validate_data_sites(breaks_view)?;

        if coeffs.nrows() == 0 {
            return Err(SplineError::EmptyData { field: "coeffs" });
        }

        if !coeffs.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "coeffs" });
        }

        let pieces = breaks_view.len() - 1;
        let cols = coeffs.ncols();
        if cols == 0 || !cols.is_multiple_of(pieces) {
            return Err(SplineError::InvalidCoefficients { cols, pieces });
        }

        Ok(Self {
            ndim: coeffs.nrows(),
            order: cols / pieces,
            pieces,
            breaks: breaks_view.to_owned().into_shared(),
            coeffs,
        })
    }

    /// Constructs a validated [`NdSpline`] from breakpoints and a coefficient matrix.
    ///
    /// This constructor never panics; it validates all inputs and delegates directly to
    /// [`NdSpline::try_new`].
    ///
    /// # Errors
    /// Returns a [`SplineError`] under the same conditions as [`NdSpline::try_new`].
    pub fn new<'a, B>(breaks: B, coeffs: Array2<T>) -> Result<Self>
    where
        T: 'a,
        B: AsArray<'a, T, Ix1>,
    {
        Self::try_new(breaks, coeffs)
    }

    /// Internal constructor used after fitting or differentiation where invariants are guaranteed.
    pub(crate) fn from_parts_unchecked(breaks: ArcArray1<T>, coeffs: Array2<T>) -> Self {
        let pieces = breaks.len() - 1;
        let cols = coeffs.ncols();
        Self {
            ndim: coeffs.nrows(),
            order: cols / pieces,
            pieces,
            breaks,
            coeffs,
        }
    }

    /// Consumes the spline and returns its underlying `(ndim, order * pieces)` coefficient matrix.
    pub(crate) fn into_coeffs(self) -> Array2<T> {
        self.coeffs
    }

    /// Returns the first derivative spline of `self`.
    ///
    /// If the original spline has polynomial `order >= 2` (e.g. `4` for cubic), the returned
    /// spline has order `order - 1` and shares the underlying breakpoint buffer in `O(1)`.
    /// For constant splines (`order <= 1`), an order-`1` zero spline is returned without panicking.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let x = array![0.0_f64, 1.0, 2.0, 3.0];
    /// let y = array![0.0_f64, 1.0, 4.0, 9.0]; // y = x^2
    /// let spline = CubicSmoothingSpline::new(&x, &y)
    ///     .with_smooth(1.0)
    ///     .fit()?;
    /// let deriv1 = spline.differentiate();
    /// let deriv2 = deriv1.differentiate();
    /// assert_eq!(deriv1.order(), 3);
    /// assert_eq!(deriv2.order(), 2);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    #[must_use]
    pub fn differentiate(&self) -> Self {
        let (_, dc) = differentiate_pp_matrix(self.order, self.pieces, self.coeffs.view());
        Self::from_parts_unchecked(self.breaks.clone(), dc)
    }

    /// Returns the `n`-th derivative spline of `self` (`n = 0` returns a clone).
    ///
    /// Each differentiation lowers the polynomial order by one. Once `n >= order` the result is
    /// the identically zero spline of order `1` (e.g. the 4th derivative of a cubic), so a large
    /// `n` is cheap and never panics.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let x = array![0.0_f64, 1.0, 2.0, 3.0, 4.0];
    /// let y = array![0.0_f64, 1.0, 4.0, 9.0, 16.0];
    /// let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
    ///
    /// let d2 = spline.differentiate_n(2);
    /// assert_eq!(d2.order(), 2);
    ///
    /// let d4 = spline.differentiate_n(4); // 4th derivative of a cubic
    /// assert!(d4.eval_1d(&[0.5, 2.5])?.iter().all(|v| *v == 0.0));
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    #[must_use]
    pub fn differentiate_n(&self, n: usize) -> Self {
        if n == 0 {
            return self.clone();
        }
        let (_, dc) = differentiate_pp_matrix_n(self.order, self.pieces, self.coeffs.view(), n);
        Self::from_parts_unchecked(self.breaks.clone(), dc)
    }

    /// Returns the antiderivative (indefinite integral) `F(x) = ∫_{breaks[0]}^{x} S(t) dt`.
    ///
    /// `F` is the inverse operation of [`differentiate`](Self::differentiate): it satisfies
    /// `F' = S` and is normalised to `F(breaks[0]) = 0`. The result has polynomial order
    /// `order + 1` (a cubic spline becomes a quartic one), shares the breakpoint buffer in
    /// `O(1)` and is continuous across all knots. Outside the breakpoint range it is
    /// extrapolated with the boundary pieces, consistent with [`NdSpline::approximate`].
    ///
    /// Typical uses: velocity → distance, power → accumulated energy, density → cumulative
    /// distribution.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::NdSpline;
    ///
    /// // Two pieces: S(x) = x on [0, 1] and S(x) = 1 + 2 (x - 1) on [1, 3].
    /// let breaks = array![0.0_f64, 1.0, 3.0];
    /// let coeffs = array![[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0]];
    /// let spline = NdSpline::try_new(&breaks, coeffs)?;
    ///
    /// let big_f = spline.antiderivative();
    /// assert_eq!(big_f.order(), 5);
    /// assert!(big_f.eval_1d(&[0.0])?[0].abs() < 1e-12); // F(x_0) = 0
    /// assert!((big_f.eval_1d(&[3.0])?[0] - 6.5).abs() < 1e-12); // total area
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    #[must_use]
    pub fn antiderivative(&self) -> Self {
        let (_, ac) = antiderivative_pp_matrix(
            self.breaks.view(),
            self.order,
            self.pieces,
            self.coeffs.view(),
        );
        Self::from_parts_unchecked(self.breaks.clone(), ac)
    }

    /// Computes the definite integral `∫_a^b S(x) dx` for every output dimension.
    ///
    /// Returns an [`Array1<T>`] of length [`ndim`](Self::ndim). The bounds may lie outside the
    /// breakpoint range (the boundary pieces are extrapolated, consistent with
    /// [`NdSpline::approximate`]) and `a > b` yields the negated integral.
    ///
    /// Integrates directly across only the pieces between `a` and `b` without allocating an
    /// intermediate antiderivative spline, avoiding both heap overhead and cancellation from large
    /// cumulative offsets far from `breaks[0]`. If you need many integrals over overlapping ranges
    /// of the same spline, building [`antiderivative`](Self::antiderivative) once can still be
    /// faster for repeated queries.
    ///
    /// # Errors
    /// Returns [`SplineError::NonFiniteInput`] if `a` or `b` is `NaN` or `±Inf`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::NdSpline;
    ///
    /// let breaks = array![0.0_f64, 1.0, 3.0];
    /// let coeffs = array![[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0]];
    /// let spline = NdSpline::try_new(&breaks, coeffs)?;
    ///
    /// assert!((spline.integrate(0.0, 3.0)?[0] - 6.5).abs() < 1e-12);
    /// assert!((spline.integrate(3.0, 0.0)?[0] + 6.5).abs() < 1e-12); // reversed bounds
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn integrate(&self, a: T, b: T) -> Result<Array1<T>> {
        if !a.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "a" });
        }
        if !b.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "b" });
        }

        Ok(integrate_pp_matrix(
            self.breaks.view(),
            self.order,
            self.pieces,
            self.coeffs.view(),
            a,
            b,
        ))
    }

    /// Computes the definite integral `∫_a^b S(x) dx` of a 1-D spline (`ndim == 1`) as a scalar
    /// with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`SplineError::NotOneDimensional`] if `self.ndim() != 1`, or
    /// [`SplineError::NonFiniteInput`] if `a` or `b` is `NaN` or `±Inf`.
    pub fn integrate_1d(&self, a: T, b: T) -> Result<T> {
        if self.ndim != 1 {
            return Err(SplineError::NotOneDimensional { ndim: self.ndim });
        }
        if !a.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "a" });
        }
        if !b.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "b" });
        }

        Ok(integrate_pp_row(
            self.breaks.view(),
            self.order,
            self.pieces,
            self.coeffs.view(),
            0,
            a,
            b,
        ))
    }

    /// Returns the number of output value dimensions (`coeffs.nrows()`).
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// Returns the polynomial order (e.g. `4` for cubic, `3` for quadratic).
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Returns the number of polynomial pieces (`breaks.len() - 1`).
    #[must_use]
    pub fn pieces(&self) -> usize {
        self.pieces
    }

    /// Returns a read-only view of the breakpoint grid.
    #[must_use]
    pub fn breaks(&self) -> ArrayView1<'_, T> {
        self.breaks.view()
    }

    /// Returns a read-only view of the `(ndim, order * pieces)` coefficient matrix.
    #[must_use]
    pub fn coeffs(&self) -> ArrayView2<'_, T> {
        self.coeffs.view()
    }

    /// Evaluates a 1-D spline (`ndim == 1`) at each coordinate in `xi`, returning a flat
    /// [`Array1<T>`] without needing `.row(0)` indexing.
    ///
    /// Unlike [`NdSpline::approximate`], this method validates `xi` consistently with
    /// [`CubicSmoothingSpline::approximate`](crate::CubicSmoothingSpline::approximate), rejecting
    /// empty or non-finite query arrays with a structured [`SplineError`].
    ///
    /// # Arguments
    /// - `xi`: non-empty 1-D array or slice of finite evaluation coordinates.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::NotOneDimensional`] if `self.ndim() != 1`,
    /// - [`SplineError::EmptyEvaluationSites`] if `xi` is empty,
    /// - [`SplineError::NonFiniteInput`] if `xi` contains `NaN` or `±Inf`.
    ///
    /// # Examples
    /// ```
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let x = [0.0_f64, 1.0, 2.0, 3.0];
    /// let y = [0.0_f64, 1.0, 4.0, 9.0];
    /// let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
    ///
    /// let yi = spline.eval_1d(&[0.5, 1.5, 2.5])?;
    /// assert_eq!(yi.len(), 3);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn eval_1d<'xi, X>(&self, xi: X) -> Result<Array1<T>>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        if self.ndim != 1 {
            return Err(SplineError::NotOneDimensional { ndim: self.ndim });
        }

        let xi_view = xi.into();
        validate_eval_sites(xi_view)?;

        let mut values = Array1::<T>::zeros(xi_view.len());
        if self.pieces == 0 || self.order == 0 {
            return Ok(values);
        }

        let breaks = self.breaks.view();
        let mut hint = 0usize;

        for (out, &x) in values.iter_mut().zip(xi_view.iter()) {
            let idx = if hint < self.pieces
                && (hint == 0 || x >= breaks[hint])
                && (hint + 1 == self.pieces || x < breaks[hint + 1])
            {
                hint
            } else {
                find_piece(breaks, self.pieces, x)
            };
            hint = idx;

            let t = x - breaks[idx];
            let mut acc = self.coeffs[[0, idx]];
            for r in 1..self.order {
                acc = MulAdd::mul_add(acc, t, self.coeffs[[0, r * self.pieces + idx]]);
            }
            *out = acc;
        }

        Ok(values)
    }

    /// Evaluates a 1-D spline (`ndim == 1`) at a single coordinate `x` with zero heap allocations.
    ///
    /// Prefer this over `eval_1d(&[x])?[0]` inside tight loops, root-finders, or non-linear
    /// optimizers. Points outside `[breaks[0], breaks[pieces]]` are extrapolated using the
    /// boundary piece.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::NotOneDimensional`] if `self.ndim() != 1`,
    /// - [`SplineError::NonFiniteInput`] if `x` is `NaN` or `±Inf`.
    ///
    /// # Examples
    /// ```
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let x = [0.0_f64, 1.0, 2.0, 3.0];
    /// let y = [0.0_f64, 2.0, 4.0, 6.0];
    /// let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
    ///
    /// assert!((spline.eval_point(1.5)? - 3.0).abs() < 1e-12);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn eval_point(&self, x: T) -> Result<T> {
        if self.ndim != 1 {
            return Err(SplineError::NotOneDimensional { ndim: self.ndim });
        }
        if !x.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "xi" });
        }
        if self.pieces == 0 || self.order == 0 {
            return Ok(T::zero());
        }

        let breaks = self.breaks.view();
        let idx = find_piece(breaks, self.pieces, x);
        let t = x - breaks[idx];
        let mut acc = self.coeffs[[0, idx]];
        for r in 1..self.order {
            acc = MulAdd::mul_add(acc, t, self.coeffs[[0, r * self.pieces + idx]]);
        }
        Ok(acc)
    }

    /// Evaluates all `ndim` output dimensions at a single coordinate `x` directly into `out` with
    /// zero heap allocations.
    ///
    /// # Errors
    /// Returns:
    /// - [`SplineError::DimensionMismatch`] if `out.len() != self.ndim()`,
    /// - [`SplineError::NonFiniteInput`] if `x` is `NaN` or `±Inf`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let t = [0.0_f64, 1.0, 2.0, 3.0];
    /// let xy = array![[0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0]];
    /// let spline = CubicSmoothingSpline::new(&t, &xy).with_smooth(1.0).fit()?;
    ///
    /// let mut buf = [0.0_f64; 2];
    /// spline.eval_point_into(1.5, &mut buf)?;
    /// assert!((buf[0] - 1.5).abs() < 1e-12);
    /// assert!((buf[1] - 4.0).abs() < 1e-12);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn eval_point_into(&self, x: T, out: &mut [T]) -> Result<()> {
        if out.len() != self.ndim {
            return Err(SplineError::DimensionMismatch {
                expected: self.ndim,
                actual: out.len(),
                context: "output slice vs spline ndim",
            });
        }
        if !x.is_finite() {
            return Err(SplineError::NonFiniteInput { field: "xi" });
        }
        if self.pieces == 0 || self.order == 0 {
            out.fill(T::zero());
            return Ok(());
        }

        let breaks = self.breaks.view();
        let idx = find_piece(breaks, self.pieces, x);
        let t = x - breaks[idx];
        for (d, slot) in out.iter_mut().enumerate() {
            let mut acc = self.coeffs[[d, idx]];
            for r in 1..self.order {
                acc = MulAdd::mul_add(acc, t, self.coeffs[[d, r * self.pieces + idx]]);
            }
            *slot = acc;
        }
        Ok(())
    }

    /// Validated multi-dimensional evaluation at query coordinates `xi`.
    ///
    /// Rejects empty or non-finite `xi` with a structured [`SplineError`], then evaluates all
    /// `ndim` output dimensions into a `(ndim, xi.len())` [`Array2<T>`].
    ///
    /// # Errors
    /// Returns [`SplineError::EmptyEvaluationSites`] if `xi` is empty or
    /// [`SplineError::NonFiniteInput`] if `xi` contains `NaN` or `±Inf`.
    pub fn try_approximate<'xi, X>(&self, xi: X) -> Result<Array2<T>>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        let xi_view = xi.into();
        validate_eval_sites(xi_view)?;
        Ok(self.approximate(xi_view))
    }

    /// Evaluates the spline at each coordinate in `xi` (**lenient**, infallible evaluation).
    ///
    /// Piece selection uses binary search with a monotonicity hint (so sorted queries run in
    /// `O(M)` and arbitrary queries in `O(M log pieces)`), followed by Horner evaluation using
    /// fused multiply-add ([`MulAdd::mul_add`]). Points outside `[breaks[0], breaks[pieces]]` are
    /// extrapolated using the boundary piece.
    ///
    /// # Evaluation semantics (lenient vs. strict)
    /// This method never fails and performs no validation of `xi`:
    /// - empty `xi` yields an array of shape `(ndim, 0)`,
    /// - a `NaN` query yields `NaN` in the corresponding output column,
    /// - `±Inf` queries are *not* rejected; they evaluate the boundary polynomial and typically
    ///   produce `±Inf` or `NaN`.
    ///
    /// The validated counterparts [`NdSpline::try_approximate`], [`NdSpline::eval_1d`],
    /// [`CubicSmoothingSpline::approximate`](crate::CubicSmoothingSpline::approximate) and
    /// [`GridSpline::approximate`](crate::GridSpline::approximate) are **strict**: they return
    /// [`SplineError::EmptyEvaluationSites`] or [`SplineError::NonFiniteInput`] instead.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use spline_approx::{CubicSmoothingSpline, SplineError};
    ///
    /// let x = array![0.0_f64, 1.0, 2.0];
    /// let y = array![0.0_f64, 1.0, 4.0];
    /// let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
    ///
    /// // Lenient: NaN propagates, no error.
    /// let lenient = spline.approximate(&[0.5, f64::NAN]);
    /// assert!(lenient[[0, 0]].is_finite() && lenient[[0, 1]].is_nan());
    ///
    /// // Strict: NaN is rejected.
    /// assert!(matches!(
    ///     spline.try_approximate(&[0.5, f64::NAN]),
    ///     Err(SplineError::NonFiniteInput { field: "xi" })
    /// ));
    /// # Ok::<(), SplineError>(())
    /// ```
    ///
    /// # Arguments
    /// - `xi`: 1-D array or slice of evaluation coordinates.
    ///
    /// # Returns
    /// Dense `Array2<T>` of shape `(ndim, xi.len())`.
    #[must_use]
    pub fn approximate<'xi, X>(&self, xi: X) -> Array2<T>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        let xi_view = xi.into();
        eval_pp_matrix(
            self.breaks.view(),
            self.order,
            self.pieces,
            self.coeffs.view(),
            xi_view,
        )
    }
}

/// Differentiates a 2-D PP coefficient matrix `(nrows, order * pieces)` once along its polynomial
/// degree blocks, returning `(new_order, differentiated_coeffs)`.
pub(crate) fn differentiate_pp_matrix<T: Real>(
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
) -> (usize, Array2<T>) {
    differentiate_pp_matrix_n(order, pieces, coeffs, 1)
}

/// Differentiates a 2-D PP coefficient matrix `(nrows, order * pieces)` `n` times in a single
/// allocation, returning `(new_order, differentiated_coeffs)`.
///
/// For `n >= order`, returns an order-`1` zero matrix `(nrows, pieces)`.
pub(crate) fn differentiate_pp_matrix_n<T: Real>(
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
    n: usize,
) -> (usize, Array2<T>) {
    let nrows = coeffs.nrows();
    if n == 0 {
        return (order, coeffs.to_owned());
    }
    if n >= order {
        return (1, Array2::<T>::zeros((nrows, pieces)));
    }

    let new_order = order - n;
    let mut dc = Array2::<T>::zeros((nrows, new_order * pieces));

    for r in 0..new_order {
        let deg = order - 1 - r;
        let mut factor = T::one();
        for k in 0..n {
            factor *= T::from_usize(deg - k);
        }
        let src = coeffs.slice(ndarray::s![.., r * pieces..(r + 1) * pieces]);
        let mut dst = dc.slice_mut(ndarray::s![.., r * pieces..(r + 1) * pieces]);
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * factor;
        }
    }

    (new_order, dc)
}

/// Evaluates the local antiderivative `∫_0^t p_{row, piece}(s) ds` without heap allocations.
#[inline]
fn eval_piece_antiderivative<T: Real>(
    coeffs: ArrayView2<'_, T>,
    order: usize,
    pieces: usize,
    row: usize,
    piece: usize,
    t: T,
) -> T {
    if order == 0 || t == T::zero() {
        return T::zero();
    }
    let mut acc = coeffs[[row, piece]] / T::from_usize(order);
    for r in 1..order {
        let coeff = coeffs[[row, r * pieces + piece]] / T::from_usize(order - r);
        acc = MulAdd::mul_add(acc, t, coeff);
    }
    acc * t
}

/// Integrates a single row of a 2-D PP coefficient matrix over `[a, b]` with zero heap
/// allocations, extrapolating boundary pieces for out-of-range bounds.
pub(crate) fn integrate_pp_row<T: Real>(
    breaks: ArrayView1<'_, T>,
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
    row: usize,
    a: T,
    b: T,
) -> T {
    if a == b || pieces == 0 || order == 0 {
        return T::zero();
    }

    let (lo, hi, negate) = if a <= b { (a, b, false) } else { (b, a, true) };
    let idx_lo = find_piece(breaks, pieces, lo);
    let idx_hi = find_piece(breaks, pieces, hi);

    let sum = if idx_lo == idx_hi {
        eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, hi - breaks[idx_lo])
            - eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, lo - breaks[idx_lo])
    } else {
        let mut acc =
            eval_piece_antiderivative(
                coeffs,
                order,
                pieces,
                row,
                idx_lo,
                breaks[idx_lo + 1] - breaks[idx_lo],
            ) - eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, lo - breaks[idx_lo]);

        for i in (idx_lo + 1)..idx_hi {
            acc +=
                eval_piece_antiderivative(coeffs, order, pieces, row, i, breaks[i + 1] - breaks[i]);
        }

        acc += eval_piece_antiderivative(coeffs, order, pieces, row, idx_hi, hi - breaks[idx_hi]);
        acc
    };

    if negate { -sum } else { sum }
}

/// Integrates every row of a 2-D PP coefficient matrix `(nrows, order * pieces)` over `[a, b]`,
/// returning a 1-D vector of length `nrows`.
pub(crate) fn integrate_pp_matrix<T: Real>(
    breaks: ArrayView1<'_, T>,
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
    a: T,
    b: T,
) -> Array1<T> {
    let nrows = coeffs.nrows();
    if a == b || pieces == 0 || order == 0 {
        return Array1::<T>::zeros(nrows);
    }

    let (lo, hi, negate) = if a <= b { (a, b, false) } else { (b, a, true) };
    let idx_lo = find_piece(breaks, pieces, lo);
    let idx_hi = find_piece(breaks, pieces, hi);
    let t_lo = lo - breaks[idx_lo];
    let t_hi = hi - breaks[idx_hi];

    Array1::from_shape_fn(nrows, |row| {
        let sum = if idx_lo == idx_hi {
            eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, t_hi)
                - eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, t_lo)
        } else {
            let mut acc = eval_piece_antiderivative(
                coeffs,
                order,
                pieces,
                row,
                idx_lo,
                breaks[idx_lo + 1] - breaks[idx_lo],
            ) - eval_piece_antiderivative(coeffs, order, pieces, row, idx_lo, t_lo);

            for i in (idx_lo + 1)..idx_hi {
                acc += eval_piece_antiderivative(
                    coeffs,
                    order,
                    pieces,
                    row,
                    i,
                    breaks[i + 1] - breaks[i],
                );
            }

            acc += eval_piece_antiderivative(coeffs, order, pieces, row, idx_hi, t_hi);
            acc
        };

        if negate { -sum } else { sum }
    })
}

/// Integrates a 2-D PP coefficient matrix `(nrows, order * pieces)` piecewise, returning
/// `(order + 1, antiderivative_coeffs)` with `F(breaks[0]) = 0` and `F` continuous at all knots.
///
/// Piece `i` becomes `F_i(t) = C_i + ∫_0^t p_i(s) ds` in the local variable `t = x - breaks[i]`,
/// where `C_i = F_{i-1}(breaks[i] - breaks[i-1])` carries the accumulated integral.
pub(crate) fn antiderivative_pp_matrix<T: Real>(
    breaks: ArrayView1<'_, T>,
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
) -> (usize, Array2<T>) {
    let nrows = coeffs.nrows();
    let new_order = order + 1;
    let mut ac = Array2::<T>::zeros((nrows, new_order * pieces));

    for d in 0..nrows {
        let mut carry = T::zero();
        for i in 0..pieces {
            // Power block `r` (degree `order - 1 - r`) integrates to degree `order - r`.
            for r in 0..order {
                let denom = T::from_usize(order - r);
                ac[[d, r * pieces + i]] = coeffs[[d, r * pieces + i]] / denom;
            }
            ac[[d, order * pieces + i]] = carry;

            // The value at this piece's right end becomes the next piece's constant term.
            let h = breaks[i + 1] - breaks[i];
            let mut acc = ac[[d, i]];
            for r in 1..new_order {
                acc = MulAdd::mul_add(acc, h, ac[[d, r * pieces + i]]);
            }
            carry = acc;
        }
    }

    (new_order, ac)
}

/// Evaluates a 2-D PP coefficient matrix `(nrows, order * pieces)` at query coordinates `xi`,
/// returning a dense `(nrows, xi.len())` matrix.
pub(crate) fn eval_pp_matrix<T: Real>(
    breaks: ArrayView1<'_, T>,
    order: usize,
    pieces: usize,
    coeffs: ArrayView2<'_, T>,
    xi_view: ArrayView1<'_, T>,
) -> Array2<T> {
    let nrows = coeffs.nrows();
    let mut values = Array2::<T>::zeros((nrows, xi_view.len()));

    if xi_view.is_empty() || pieces == 0 || order == 0 {
        return values;
    }

    let mut hint = 0usize;

    for (col, &x) in xi_view.iter().enumerate() {
        if x.is_nan() {
            for d in 0..nrows {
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
        for d in 0..nrows {
            let mut acc = coeffs[[d, idx]];
            for r in 1..order {
                acc = MulAdd::mul_add(acc, t, coeffs[[d, r * pieces + idx]]);
            }
            values[[d, col]] = acc;
        }
    }

    values
}

/// Binary search for the piece index `idx` in `0..pieces` containing non-`NaN` coordinate `x`.
#[inline]
pub(crate) fn find_piece<T: Real>(breaks: ArrayView1<'_, T>, pieces: usize, x: T) -> usize {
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

/// Validates that data sites `x` are finite, strictly increasing, and safely representable.
///
/// # Errors
/// Returns [`SplineError::NonFiniteInput`], [`SplineError::NonMonotonicSites`], or
/// [`SplineError::InvalidSiteSpacing`] if any condition fails.
pub(crate) fn validate_data_sites<T: Real>(x: ArrayView1<'_, T>) -> Result<()> {
    if !x.iter().all(|v| v.is_finite()) {
        return Err(SplineError::NonFiniteInput { field: "x" });
    }

    for w in x.windows(2) {
        let e1 = w[0];
        let e2 = w[1];
        if e2.partial_cmp(&e1) != Some(Ordering::Greater) {
            return Err(SplineError::NonMonotonicSites);
        }

        let dx = e2 - e1;
        let scale = e1.abs().max(e2.abs());
        if scale > T::zero() && dx <= T::epsilon() * scale {
            return Err(SplineError::InvalidSiteSpacing);
        }

        let odx = T::one() / dx;
        let odx2 = odx * odx;
        if !(dx.is_finite()
            && dx > T::zero()
            && odx.is_finite()
            && odx2.is_finite()
            && odx2 > T::zero())
        {
            return Err(SplineError::InvalidSiteSpacing);
        }
    }

    Ok(())
}

/// Validates that evaluation sites `xi` are non-empty and finite.
pub(crate) fn validate_eval_sites<T: Real>(xi: ArrayView1<'_, T>) -> Result<()> {
    if xi.is_empty() {
        return Err(SplineError::EmptyEvaluationSites);
    }
    if !xi.iter().all(|v| v.is_finite()) {
        return Err(SplineError::NonFiniteInput { field: "xi" });
    }
    Ok(())
}
