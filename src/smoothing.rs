//! High-level builder for natural cubic smoothing splines.

use std::cmp::Ordering;

use ndarray::{
    Array, Array1, Array2, ArrayView, ArrayView1, ArrayView2, AsArray, Axis, CowArray, Dimension,
    IntoDimension, Ix2, Slice, s,
};

use crate::error::{Result, SplineError};
use crate::linalg::{PentadiagonalLdlt, build_smoothing_bands};
use crate::spline::{NdSpline, validate_data_sites, validate_eval_sites};
use crate::traits::Real;

/// Builder and evaluator for natural cubic smoothing splines over 1-D or N-D sample arrays.
///
/// Given strictly increasing data sites `x` and samples `y` (1-D or N-D along a selectable
/// `axis`), `CubicSmoothingSpline` minimizes:
///
/// ```text
/// p * sum_i w_i * (y_i - S(x_i))^2 + (1 - p) * integral (S''(t))^2 dt
/// ```
///
/// where `p = smooth` in `[0, 1]` balances data fidelity against curvature:
/// - `smooth = 1.0`: exact natural cubic spline interpolation (`S(x_i) = y_i`).
/// - `smooth = 0.0`: weighted linear least-squares regression (zero curvature everywhere).
/// - `None` (default): automatically selects `p` via the `csaps` trace-ratio heuristic.
///
/// Note that for intermediate values `0 < p < 1`, the effective smoothing strength depends on
/// the scale of `x` and `weights`.
///
/// By default `x` must be strictly increasing. Call [`with_sorting`](Self::with_sorting) to accept
/// unsorted sites and merge duplicated sites automatically.
///
/// # Evaluation semantics
/// [`approximate`](Self::approximate) and [`eval_1d`](Self::eval_1d) are **strict**: empty,
/// `NaN`, or `±Inf` query sites are rejected with a [`SplineError`]. The raw
/// [`NdSpline::approximate`] is **lenient** (it propagates `NaN` and never fails); see its
/// documentation for details.
#[derive(Debug, Clone)]
pub struct CubicSmoothingSpline<'a, T, D>
where
    T: Real,
    D: Dimension,
{
    x: ArrayView1<'a, T>,
    y: ArrayView<'a, T, D>,
    axis: Option<Axis>,
    weights: Option<ArrayView1<'a, T>>,
    smooth: Option<T>,
    sort_data: bool,
    spline: Option<NdSpline<T>>,
}

impl<'a, T, D> CubicSmoothingSpline<'a, T, D>
where
    T: Real,
    D: Dimension,
{
    /// Creates a new smoothing spline builder from data sites `x` and sample values `y`.
    ///
    /// By default, samples are assumed to lie along the last axis of `y`, all weights are `1.0`,
    /// and the smoothing parameter is estimated automatically during [`build`](Self::build).
    ///
    /// # Arguments
    /// - `x`: strictly increasing 1-D data sites.
    /// - `y`: 1-D or N-D sample array whose length along the sample axis matches `x.len()`.
    #[must_use]
    pub fn new<X, Y>(x: X, y: Y) -> Self
    where
        X: AsArray<'a, T>,
        Y: AsArray<'a, T, D>,
    {
        Self {
            x: x.into(),
            y: y.into(),
            axis: None,
            weights: None,
            smooth: None,
            sort_data: false,
            spline: None,
        }
    }

    /// Selects the axis of `y` along which samples are indexed (defaults to `Axis(y.ndim() - 1)`).
    ///
    /// Changing the axis invalidates any previously built spline.
    #[must_use]
    pub fn with_axis(mut self, axis: Axis) -> Self {
        self.invalidate();
        self.axis = Some(axis);
        self
    }

    /// Attaches strictly positive pointwise weights `w_i > 0` matching the length of `x`.
    ///
    /// Larger weights pull the smoothed curve closer to the corresponding data point `y_i`
    /// (corresponding to diagonal penalty `W^{-1} = diag(1 / w_i)`).
    /// Changing the weights invalidates any previously built spline.
    #[must_use]
    pub fn with_weights<W>(mut self, weights: W) -> Self
    where
        W: AsArray<'a, T>,
    {
        self.invalidate();
        self.weights = Some(weights.into());
        self
    }

    /// Sets the smoothing parameter `smooth` in `[0, 1]`.
    ///
    /// - `1.0` produces an exact natural cubic interpolant.
    /// - `0.0` produces a weighted linear regression fit.
    ///
    /// Changing `smooth` invalidates any previously built spline.
    #[must_use]
    pub fn with_smooth(mut self, smooth: T) -> Self {
        self.invalidate();
        self.smooth = Some(smooth);
        self
    }

    /// Accepts unsorted and/or duplicated data sites `x` by sorting them and merging duplicates
    /// before fitting.
    ///
    /// Without this option, `x` must be strictly increasing and any violation is reported as
    /// [`SplineError::NonMonotonicSites`]. With sorting enabled:
    ///
    /// - `x`, `y` (along the sample axis) and `weights` are permuted consistently so that `x`
    ///   becomes ascending (the sort is stable),
    /// - samples with *exactly equal* `x` are merged into one site whose `y` is the
    ///   weight-weighted mean of the duplicates and whose weight is the **sum** of their weights
    ///   (each duplicate counts with weight `1.0` when no weights were given). For the
    ///   least-squares objective this is exactly equivalent to keeping all duplicates as
    ///   separate samples, up to an additive constant,
    /// - `NaN` / `±Inf` in `x` is still rejected with [`SplineError::NonFiniteInput`], and
    ///   sites that are only *nearly* equal (relative spacing below machine epsilon) are still
    ///   rejected by the usual spacing validation,
    /// - at least two **distinct** sites must remain, otherwise
    ///   [`SplineError::TooFewPoints`] is returned.
    ///
    /// The caller's input arrays are never modified. Changing this option invalidates any
    /// previously built spline.
    ///
    /// # Examples
    /// ```
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// // Unsorted sites with two repeated measurements at x = 2.0.
    /// let x = [3.0_f64, 1.0, 2.0, 2.0, 0.0];
    /// let y = [3.1_f64, 0.9, 2.0, 2.2, 0.1];
    ///
    /// let spline = CubicSmoothingSpline::new(&x, &y)
    ///     .with_sorting()
    ///     .with_smooth(1.0)
    ///     .fit()?;
    ///
    /// assert_eq!(spline.breaks().len(), 4); // 0, 1, 2, 3
    /// // Interpolation passes through the mean of the duplicates at x = 2.
    /// assert!((spline.eval_1d(&[2.0])?[0] - 2.1).abs() < 1e-12);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    #[must_use]
    pub fn with_sorting(mut self) -> Self {
        self.invalidate();
        self.sort_data = true;
        self
    }

    /// Validates all inputs, fits the cubic smoothing spline, and stores the resulting [`NdSpline`].
    ///
    /// If you only need the owned [`NdSpline`] (and do not need to keep the builder for reshaped
    /// N-D evaluation or inspecting [`try_smooth`](Self::try_smooth)), prefer [`fit`](Self::fit).
    ///
    /// # Errors
    /// Returns a [`SplineError`] if:
    /// - `x` has fewer than 2 points (distinct points with [`with_sorting`](Self::with_sorting)),
    ///   contains non-finite values, is not strictly increasing (unless
    ///   [`with_sorting`](Self::with_sorting) is enabled), or has unrepresentable spacing,
    /// - `y` is 0-D, empty, contains non-finite values, or does not match `x.len()` along `axis`,
    /// - `axis` is out of bounds for `y.ndim()`,
    /// - `weights` has a mismatched length or contains non-finite / non-positive (`<= 0`) values,
    /// - `smooth` is non-finite or outside `[0, 1]`,
    /// - the linear system solver encounters a numerical failure.
    pub fn build(mut self) -> Result<Self> {
        if self.sort_data {
            let prepared = self.prepare_sorted_data()?;
            let weights = prepared.weights.as_ref().map(|w| w.view());
            self.build_spline(prepared.x.view(), prepared.y.view(), weights)?;
        } else {
            self.validate_build_param(false)?;
            // Views are cheap to clone (no data is copied).
            let (x, y, weights) = (self.x, self.y.clone(), self.weights);
            self.build_spline(x, y, weights)?;
        }
        Ok(self)
    }

    /// Validates all inputs, fits the natural cubic smoothing spline, and directly returns the
    /// owned, lifetime-free [`NdSpline<T>`].
    ///
    /// This avoids the `build()?.into_spline()` two-step pattern and never requires unwrapping an
    /// `Option`.
    ///
    /// # Errors
    /// Returns a [`SplineError`] under the same conditions as [`build`](Self::build).
    ///
    /// # Examples
    /// ```
    /// use spline_approx::CubicSmoothingSpline;
    ///
    /// let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
    /// let y = [0.0_f64, 0.9, 1.8, 3.1, 3.9];
    ///
    /// let spline = CubicSmoothingSpline::new(&x, &y)
    ///     .with_smooth(0.85)
    ///     .fit()?;
    ///
    /// let yi = spline.eval_1d(&[0.5, 1.5, 2.5, 3.5])?;
    /// assert_eq!(yi.len(), 4);
    /// # Ok::<(), spline_approx::SplineError>(())
    /// ```
    pub fn fit(self) -> Result<NdSpline<T>> {
        self.build()?.try_into_spline()
    }

    /// Evaluates the fitted spline at query coordinates `xi` (**strict** evaluation).
    ///
    /// The returned array preserves the shape of `y`, replacing the sample axis length with `xi.len()`.
    ///
    /// Unlike the lenient [`NdSpline::approximate`], which propagates `NaN` and accepts empty
    /// input, this method validates `xi` and reports problems as errors. Use
    /// [`try_spline`](Self::try_spline) to reach the lenient raw evaluator if you need it.
    ///
    /// # Arguments
    /// - `xi`: non-empty 1-D array or slice of finite query coordinates.
    ///
    /// # Errors
    /// Returns [`SplineError::EmptyEvaluationSites`] if `xi` is empty,
    /// [`SplineError::NonFiniteInput`] if `xi` contains `NaN` or `±Inf`,
    /// [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet, or
    /// [`SplineError::ReshapeFrom2d`] if reshaping fails.
    pub fn approximate<'xi, X>(&self, xi: X) -> Result<Array<T, D>>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        let xi_view = xi.into();
        self.validate_approximate_param(xi_view)?;
        self.approximate_values(xi_view)
    }

    /// Evaluates a built 1-D spline (`ndim == 1`) at query coordinates `xi`, returning a flat
    /// [`Array1<T>`].
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet,
    /// [`SplineError::NotOneDimensional`] if the fitted spline has `ndim != 1`,
    /// [`SplineError::EmptyEvaluationSites`] if `xi` is empty, or
    /// [`SplineError::NonFiniteInput`] if `xi` contains `NaN` or `±Inf`.
    pub fn eval_1d<'xi, X>(&self, xi: X) -> Result<Array1<T>>
    where
        T: 'xi,
        X: AsArray<'xi, T>,
    {
        self.try_spline()?.eval_1d(xi)
    }

    /// Evaluates a built 1-D spline (`ndim == 1`) at a single coordinate `x` with zero heap
    /// allocations.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet,
    /// [`SplineError::NotOneDimensional`] if the fitted spline has `ndim != 1`, or
    /// [`SplineError::NonFiniteInput`] if `x` is `NaN` or `±Inf`.
    pub fn eval_point(&self, x: T) -> Result<T> {
        self.try_spline()?.eval_point(x)
    }

    /// Borrows the fitted [`NdSpline`], or returns `None` if [`build`](Self::build) has not been called.
    #[must_use]
    pub fn spline(&self) -> Option<&NdSpline<T>> {
        self.spline.as_ref()
    }

    /// Borrows the fitted [`NdSpline`], returning [`SplineError::NotBuilt`] if [`build`](Self::build)
    /// has not been called yet.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] when called on an unbuilt builder.
    pub fn try_spline(&self) -> Result<&NdSpline<T>> {
        self.spline.as_ref().ok_or(SplineError::NotBuilt)
    }

    /// Consumes the builder and returns the owned, lifetime-free [`NdSpline`], if built.
    ///
    /// Because [`NdSpline<T>`] owns its breakpoints and coefficients, it can be returned from
    /// functions, stored in long-lived structs, or sent across threads independently of `x` and `y`.
    #[must_use]
    pub fn into_spline(self) -> Option<NdSpline<T>> {
        self.spline
    }

    /// Consumes the builder and returns the owned, lifetime-free [`NdSpline`], or
    /// [`SplineError::NotBuilt`] if [`build`](Self::build) has not been called yet.
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] when called on an unbuilt builder.
    pub fn try_into_spline(self) -> Result<NdSpline<T>> {
        self.spline.ok_or(SplineError::NotBuilt)
    }

    /// Returns the smoothing parameter in `[0, 1]`, if set or already estimated by [`build`](Self::build).
    #[must_use]
    pub fn smooth(&self) -> Option<T> {
        self.smooth
    }

    /// Returns the resolved smoothing parameter in `[0, 1]`, or [`SplineError::NotBuilt`] if
    /// neither explicitly set nor yet estimated by [`build`](Self::build).
    ///
    /// # Errors
    /// Returns [`SplineError::NotBuilt`] if no smoothing parameter is available yet.
    pub fn try_smooth(&self) -> Result<T> {
        self.smooth.ok_or(SplineError::NotBuilt)
    }

    /// Clears any cached fitted spline when configuration changes.
    fn invalidate(&mut self) {
        self.spline = None;
    }

    /// Evaluates the built spline in 2-D and reshapes back to `y`'s dimensionality.
    fn approximate_values(&self, xi: ArrayView1<'_, T>) -> Result<Array<T, D>> {
        let (Some(axis), Some(spline)) = (self.axis, self.spline.as_ref()) else {
            return Err(SplineError::NotBuilt);
        };

        let mut shape_tmp = self.y.shape().to_owned();
        let Some(slot) = shape_tmp.get_mut(axis.0) else {
            return Err(SplineError::AxisOutOfBounds {
                axis: axis.0,
                ndim: self.y.ndim(),
            });
        };
        *slot = xi.len();

        let shape: D = dim_from_vec(self.y.ndim(), shape_tmp);
        let yi_2d = spline.approximate(xi);
        from_2d_owned(yi_2d, shape, axis)
    }

    /// Validates all parameters required before fitting.
    ///
    /// With `allow_unsorted`, `x` only has to be finite; ordering and spacing are validated
    /// after sorting and merging in [`prepare_sorted_data`](Self::prepare_sorted_data).
    fn validate_build_param(&self, allow_unsorted: bool) -> Result<()> {
        let x_size = self.x.len();

        if x_size < 2 {
            return Err(SplineError::TooFewPoints {
                actual: x_size,
                minimum: 2,
            });
        }

        if allow_unsorted {
            if !self.x.iter().all(|v| v.is_finite()) {
                return Err(SplineError::NonFiniteInput { field: "x" });
            }
        } else {
            validate_data_sites(self.x)?;
        }

        if self.y.ndim() == 0 {
            return Err(SplineError::ZeroDimensionalData);
        }

        if self.y.is_empty() {
            return Err(SplineError::EmptyData { field: "y" });
        }

        if !self.y.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "y" });
        }

        let default_axis = Axis(self.y.ndim() - 1);
        let axis = match self.axis {
            Some(a) => a,
            None => default_axis,
        };

        if axis > default_axis {
            return Err(SplineError::AxisOutOfBounds {
                axis: axis.0,
                ndim: self.y.ndim(),
            });
        }

        let y_size = self.y.len_of(axis);
        if x_size != y_size {
            return Err(SplineError::DimensionMismatch {
                expected: x_size,
                actual: y_size,
                context: "y along sample axis vs x",
            });
        }

        if let Some(weights) = self.weights {
            let w_size = weights.len();
            if w_size != x_size {
                return Err(SplineError::DimensionMismatch {
                    expected: x_size,
                    actual: w_size,
                    context: "weights vs x",
                });
            }

            if weights
                .iter()
                .any(|&w| !w.is_finite() || w <= T::zero() || !(T::one() / w).is_finite())
            {
                return Err(SplineError::InvalidWeight);
            }
        }

        if let Some(smooth) = self.smooth {
            validate_smooth_value(smooth)?;
        }

        Ok(())
    }

    /// Validates the raw inputs, sorts the sites ascending (stable), and merges duplicated sites
    /// into weight-averaged samples. See [`with_sorting`](Self::with_sorting).
    fn prepare_sorted_data(&self) -> Result<PreparedData<T, D>> {
        self.validate_build_param(true)?;

        let n = self.x.len();
        let ndim = self.y.ndim();
        let axis = match self.axis {
            Some(a) => a,
            None => Axis(ndim.saturating_sub(1)),
        };

        // Stable ascending order; all sites are finite so `partial_cmp` is always `Some`.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| match self.x[a].partial_cmp(&self.x[b]) {
            Some(ord) => ord,
            None => Ordering::Equal,
        });

        // Group the indices of exactly equal sites.
        let mut x_unique: Vec<T> = Vec::with_capacity(n);
        let mut groups: Vec<Vec<usize>> = Vec::with_capacity(n);
        for &idx in &order {
            let xv = self.x[idx];
            let same_as_last = x_unique.last().is_some_and(|&last| last == xv);
            if same_as_last {
                if let Some(group) = groups.last_mut() {
                    group.push(idx);
                }
            } else {
                x_unique.push(xv);
                groups.push(vec![idx]);
            }
        }

        let m = groups.len();
        if m < 2 {
            return Err(SplineError::TooFewPoints {
                actual: m,
                minimum: 2,
            });
        }

        let weight_at = |i: usize| -> T {
            match self.weights {
                Some(w) => w[i],
                None => T::one(),
            }
        };

        // Merged weight = sum of the weights of all duplicates.
        let mut merged_weights: Vec<T> = Vec::with_capacity(m);
        for group in &groups {
            let sum = group.iter().fold(T::zero(), |acc, &i| acc + weight_at(i));
            if !(sum.is_finite() && sum > T::zero() && (T::one() / sum).is_finite()) {
                return Err(SplineError::InvalidWeight);
            }
            merged_weights.push(sum);
        }

        // Weighted mean of `y` over every duplicate group, along the sample axis.
        let y2 = to_2d(self.y.view(), axis)?;
        let mut merged = Array2::<T>::zeros((y2.nrows(), m));
        for (g_idx, group) in groups.iter().enumerate() {
            let mut dst = merged.column_mut(g_idx);
            if let [only] = group.as_slice() {
                // Singleton groups are copied verbatim (no rounding from `y * w / w`).
                dst.assign(&y2.column(*only));
                continue;
            }
            let wsum = merged_weights[g_idx];
            for &i in group {
                let wi = weight_at(i);
                dst.zip_mut_with(&y2.column(i), |d, &s| *d += s * wi);
            }
            dst.mapv_inplace(|v| v / wsum);
        }
        if !merged.iter().all(|v| v.is_finite()) {
            return Err(SplineError::NonFiniteInput { field: "y" });
        }

        let mut shape_vec = self.y.shape().to_vec();
        if let Some(slot) = shape_vec.get_mut(axis.0) {
            *slot = m;
        }
        let y_sorted: Array<T, D> =
            from_2d_owned(merged, dim_from_vec::<D>(ndim, shape_vec), axis)?;

        let x_sorted = Array1::from_vec(x_unique);
        validate_data_sites(x_sorted.view())?;

        let needs_weights = self.weights.is_some() || m < n;
        let weights = needs_weights.then(|| Array1::from_vec(merged_weights));

        Ok(PreparedData {
            x: x_sorted,
            y: y_sorted,
            weights,
        })
    }

    /// Validates query coordinates and ensures the spline has already been built.
    fn validate_approximate_param(&self, xi: ArrayView1<'_, T>) -> Result<()> {
        validate_eval_sites(xi)?;

        if self.spline.is_none() {
            return Err(SplineError::NotBuilt);
        }

        Ok(())
    }

    /// Assembles and solves the pentadiagonal smoothing spline equations and recovers `NdSpline`.
    ///
    /// `breaks`, `y_nd`, and `weights` are the (already validated, strictly increasing) data to
    /// fit; they are passed explicitly so that sorted/merged copies can be used.
    fn build_spline(
        &mut self,
        breaks: ArrayView1<'_, T>,
        y_nd: ArrayView<'_, T, D>,
        weights: Option<ArrayView1<'_, T>>,
    ) -> Result<()> {
        let breaks_shared = breaks.to_owned().into_shared();
        let axis = match self.axis {
            Some(a) => a,
            None => Axis(y_nd.ndim().saturating_sub(1)),
        };
        self.axis = Some(axis);

        let y = to_2d(y_nd, axis)?;
        let pcount = breaks.len();

        // Degenerate case: 2 data sites -> exact line represented in cubic order=4 layout.
        if pcount == 2 {
            let dydx = diff(y.view(), Some(Axis(1))) / &diff(breaks, None);
            let mut coeffs = Array2::<T>::zeros((y.nrows(), 4));
            coeffs.column_mut(2).assign(&dydx.column(0));
            coeffs.column_mut(3).assign(&y.column(0));

            self.smooth.get_or_insert(T::one());
            self.spline = Some(NdSpline::from_parts_unchecked(breaks_shared, coeffs));
            return Ok(());
        }

        // Exact direct solution for smooth == 0.0 avoids O(N^4) ill-conditioning.
        if self.smooth == Some(T::zero()) {
            let coeffs = fit_weighted_linear(breaks, y.view(), weights)?;
            self.spline = Some(NdSpline::from_parts_unchecked(breaks_shared, coeffs));
            return Ok(());
        }

        let dx = diff(breaks, None);
        let system = build_smoothing_bands(dx.view(), weights, self.smooth)?;
        let smooth = system.smooth;

        // Guard against underflowed automatic smooth == 0.0 falling back cleanly to WLS.
        if smooth == T::zero() {
            let coeffs = fit_weighted_linear(breaks, y.view(), weights)?;
            self.smooth = Some(smooth);
            self.spline = Some(NdSpline::from_parts_unchecked(breaks_shared, coeffs));
            return Ok(());
        }

        let dydx = diff(y.view(), Some(Axis(1))) / &dx;
        let b = diff(&dydx, Some(Axis(1))).t().to_owned();
        drop(dydx);

        let ldlt = PentadiagonalLdlt::factorize(&system.diag, &system.sub1, &system.sub2)?;
        let usol = ldlt.solve_matrix(&b)?;

        let s1 = T::SIX * (T::one() - smooth);

        // Recover cubic polynomial coefficients in (ndim, 4 * pieces) layout.
        let coeffs = {
            let vpad = |arr: &Array2<T>| -> Array2<T> {
                let mut out = Array2::<T>::zeros((arr.nrows() + 2, arr.ncols()));
                out.slice_mut(s![1..=arr.nrows(), ..]).assign(arr);
                out
            };

            let dx_col = dx.insert_axis(Axis(1));

            // Smoothed ordinates at data sites: yi = y^T - s1 * W^{-1} * d2.
            let yi = {
                let d1 = diff(&vpad(&usol), Some(Axis(0))) / &dx_col;
                let d2 = diff(&vpad(&d1), Some(Axis(0)));
                drop(d1);

                let wd2 = match weights {
                    Some(w) => {
                        let scale_factors = w.mapv(|wi| s1 / wi);
                        &d2 * &scale_factors.insert_axis(Axis(1))
                    }
                    None => &d2 * s1,
                };

                &y.t() - &wd2
            };

            let c3 = vpad(&(usol * smooth));
            let c3_head = c3.slice(s![..-1, ..]);
            let c3_tail = c3.slice(s![1.., ..]);

            let p1 = diff(&c3, Some(Axis(0))) / &dx_col;
            let p2 = &c3_head * T::THREE;
            let p3 = diff(&yi, Some(Axis(0))) / &dx_col - (&c3_head * T::TWO + c3_tail) * &dx_col;
            let p4 = yi.slice(s![..-1, ..]);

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
        self.spline = Some(NdSpline::from_parts_unchecked(breaks_shared, coeffs));

        Ok(())
    }
}

/// Owned, sorted, duplicate-merged copy of the fit data produced by
/// [`CubicSmoothingSpline::with_sorting`].
struct PreparedData<T: Real, D: Dimension> {
    x: Array1<T>,
    y: Array<T, D>,
    weights: Option<Array1<T>>,
}

/// Validates that `smooth` is finite and within `[0, 1]`.
pub(crate) fn validate_smooth_value<T: Real>(smooth: T) -> Result<()> {
    if !smooth.is_finite() || !(T::zero()..=T::one()).contains(&smooth) {
        return Err(SplineError::InvalidSmooth {
            value: format!("{smooth:?}"),
        });
    }
    Ok(())
}

/// Computes exact weighted linear least-squares regression in `O(N)` for `smooth == 0.0`,
/// storing the resulting linear polynomials in the `(ndim, 4 * pieces)` cubic layout.
fn fit_weighted_linear<T: Real>(
    breaks: ArrayView1<'_, T>,
    y: ArrayView2<'_, T>,
    weights: Option<ArrayView1<'_, T>>,
) -> Result<Array2<T>> {
    let pcount = breaks.len();
    let pieces = pcount - 1;
    let ndim = y.nrows();

    let w_sum = match weights {
        Some(w) => w.sum(),
        None => T::from_usize(pcount),
    };
    if !(w_sum > T::zero() && w_sum.is_finite()) {
        return Err(SplineError::SolverFailed(
            "invalid total weight sum in linear regression".to_string(),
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
        return Err(SplineError::SolverFailed(
            "degenerate data site variance in linear regression".to_string(),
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
            return Err(SplineError::SolverFailed(
                "non-finite slope in linear regression".to_string(),
            ));
        }

        for j in 0..pieces {
            coeffs[[d, 2 * pieces + j]] = beta;
            coeffs[[d, 3 * pieces + j]] = y_mean + beta * (breaks[j] - x_mean);
        }
    }

    Ok(coeffs)
}

/// Computes the first forward difference along `axis` (defaults to the last axis).
fn diff<'a, T, D, V>(data: V, axis: Option<Axis>) -> Array<T, D>
where
    T: Real + 'a,
    D: Dimension,
    V: AsArray<'a, T, D>,
{
    let data_view = data.into();
    let axis = match axis {
        Some(a) => a,
        None => Axis(data_view.ndim().saturating_sub(1)),
    };

    let head = data_view.slice_axis(axis, Slice::from(..-1));
    let tail = data_view.slice_axis(axis, Slice::from(1..));

    &tail - &head
}

/// Permutes and reshapes an N-D array into 2-D `(prod(other_axes), axis_len)`.
///
/// Uses a zero-copy view when strides are contiguous, falling back to a contiguous copy
/// when `axis` is not the trailing C-order axis.
pub(crate) fn to_2d<'a, T: 'a + Clone, D, I>(data: I, axis: Axis) -> Result<CowArray<'a, T, Ix2>>
where
    D: Dimension,
    I: AsArray<'a, T, D>,
{
    let data_view = data.into();
    let ndim = data_view.ndim();
    if ndim == 0 {
        return Err(SplineError::ZeroDimensionalData);
    }
    if axis.0 >= ndim {
        return Err(SplineError::AxisOutOfBounds { axis: axis.0, ndim });
    }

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
        Err(error) => Err(SplineError::ReshapeTo2d {
            input_shape: shape,
            output_shape: new_shape.to_vec(),
            axis: axis.0,
            source: error,
        }),
    }
}

/// Inverse of [`to_2d`] for an owned 2-D matrix: reshapes `(m, n)` into `shape` with
/// the sample dimension restored to `axis`.
pub(crate) fn from_2d_owned<T, D, S>(
    data: Array2<T>,
    shape: S,
    axis: Axis,
) -> Result<Array<T, S::Dim>>
where
    T: Clone,
    D: Dimension,
    S: IntoDimension<Dim = D>,
{
    let shape = shape.into_dimension();
    let ndim = shape.ndim();
    if ndim == 0 {
        return Err(SplineError::ZeroDimensionalData);
    }
    if axis.0 >= ndim {
        return Err(SplineError::AxisOutOfBounds { axis: axis.0, ndim });
    }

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
                let mut axes_tmp: Vec<usize> = (0..ndim).collect();
                let Some(end_axis) = axes_tmp.pop() else {
                    return Err(SplineError::ZeroDimensionalData);
                };
                axes_tmp.insert(axis.0, end_axis);

                let axes: D = dim_from_vec(ndim, axes_tmp);
                Ok(arr_nd.permuted_axes(axes).as_standard_layout().into_owned())
            }
        }
        Err(error) => Err(SplineError::ReshapeFrom2d {
            input_shape,
            output_shape: new_shape_vec,
            axis: axis.0,
            source: error,
        }),
    }
}

/// Constructs an `ndarray::Dimension` of rank `ndim` from a dimension vector.
pub(crate) fn dim_from_vec<D: Dimension>(ndim: usize, dimv: Vec<usize>) -> D {
    let mut dim = D::zeros(ndim);
    for (slot, val) in dim.as_array_view_mut().iter_mut().zip(dimv) {
        *slot = val;
    }
    dim
}
