    //! Cubic smoothing splines on top of `ndarray` using sparse linear algebra (`sprs`, `sprs_ldl`).
    //!
    //! This module provides:
    //! - `NdSpline`: a compact piecewise-polynomial representation (multiple output dimensions),
    //! - `CubicSmoothingSpline`: a builder that fits a cubic smoothing spline to data with optional
    //!   weights and smoothing parameter, producing an `NdSpline` you can evaluate or differentiate.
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
    use itertools::Itertools;
    use ndarray::NdFloat;
    use ndarray::ShapeError;
    use ndarray::{Array, Array2, ArrayView, ArrayView1, ArrayView2, AsArray, Axis, Dimension};
    use ndarray::{IntoDimension, Slice};
    use ndarray::{concatenate, prelude::*, s};
    use num_traits::{Float, MulAdd, Num};
    use std::iter::FromIterator;
    use std::ops::{Add, Mul};
    use thiserror::Error;

    use sprs::{CsMat, IndPtrBase, Shape, TriMat};
    use sprs_ldl::LdlNumeric;

    /// Convenience alias for fallible operations in this module.
    type Result<T> = std::result::Result<T, CsapsError>;

    /// A piecewise-polynomial spline in 1D with possibly multi-dimensional values.
    ///
    /// - `ndim`: number of value dimensions (rows of `coeffs`)
    /// - `order`: polynomial order (e.g. `4` for cubic)
    /// - `pieces`: number of intervals, equals `breaks.len() - 1`
    /// - `breaks`: strictly increasing grid points `x_0 < x_1 < ... < x_N`
    /// - `coeffs`: shape `(ndim, order * pieces)` as described in the module header
    #[derive(Debug)]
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
        /// # Panics/Assumptions
        /// - Assumes `coeffs.shape() == (ndim, order * pieces)` where `pieces = breaks.len() - 1`.
        /// - Assumes `breaks` is strictly increasing.
        pub fn new(breaks: ArrayView1<'a, T>, coeffs: Array2<T>) -> NdSpline<'a, T> {
            let c_shape = coeffs.shape();
            let ndim = c_shape[0];
            let pieces = breaks.len() - 1;
            let order = c_shape[1] / pieces;

            NdSpline {
                ndim,
                order,
                pieces,
                breaks,
                coeffs,
            }
        }

        /// Returns the first derivative spline.
        ///
        /// If the original spline has order `k` (e.g. `k=4` for cubic), the derivative has order `k-1`.
        /// Coefficients are scaled per piece by the corresponding polynomial degree.
        pub fn differentiate(&'a self) -> NdSpline<'a, T> {
            let order = self.order();
            assert!(order >= 2, "need order >= 2 to take a derivative");

            let pieces = self.pieces();
            let ndim = self.ndim();

            let c = self.coeffs(); // shape: (ndim, order * pieces)
            let mut dc = Array2::<T>::zeros((ndim, (order - 1) * pieces));

            // For each power block r (0..order-2), scale by (order-1-r)
            // and copy the corresponding piecewise block.
            for r in 0..(order - 1) {
                let factor = T::from::<f64>((order - 1 - r) as f64).unwrap();
                let src = c.slice(s![.., r * pieces..(r + 1) * pieces]);
                let mut dst = dc.slice_mut(s![.., r * pieces..(r + 1) * pieces]);
                dst.assign(&(&src * factor));
            }

            NdSpline::new(self.breaks(), dc)
        }

        /// Number of output dimensions of the spline.
        pub fn ndim(&self) -> usize {
            self.ndim
        }

        /// Polynomial order (e.g. `4` for cubic).
        pub fn order(&self) -> usize {
            self.order
        }

        /// Number of pieces (intervals).
        pub fn pieces(&self) -> usize {
            self.pieces
        }

        /// Returns a view of the breakpoints.
        pub fn breaks(&self) -> ArrayView1<'_, T> {
            self.breaks.view()
        }

        /// Returns a view of the coefficients matrix.
        pub fn coeffs(&self) -> ArrayView2<'_, T> {
            self.coeffs.view()
        }

        /// Evaluates the spline at `xi` (1D array) returning a `(ndim, xi.len())` dense array.
        ///
        /// Internally this performs piece selection (via `digitize`) and evaluates
        /// the local polynomial using a Horner-like scheme over the power blocks.
        pub fn approximate(&self, xi: ArrayView1<'a, T>) -> Array2<T> {
            Self::approximate_spline(
                self.order,
                self.pieces,
                self.breaks.view(),
                self.coeffs.view(),
                xi,
            )
        }

        /// Implementation detail: evaluate given the raw spline ingredients.
        /// See `approximate` for the public-facing API.
        fn approximate_spline(
            order: usize,
            pieces: usize,
            breaks: ArrayView1<'_, T>,
            coeffs: ArrayView2<'_, T>,
            xi: ArrayView1<'a, T>,
        ) -> Array2<T> {
            // Build edges that cover all real numbers so every `xi` maps to exactly one interval.
            // We add -inf and +inf around the interior mesh (breaks[1..-1]).
            let edges = {
                let mesh = breaks.slice(s![1 as i32..-1]);
                let one = Array1::<T>::ones((1,));
                let left_bound = &one * T::neg_infinity();
                let right_bound = &one * T::infinity();

                concatenate![Axis(0), left_bound, mesh, right_bound]
            };

            // For each xi, find its piece index (0-based). Indices are in 0..pieces-1.
            let mut indices = digitize(&xi, &edges);

            // Convert to local coordinates by subtracting the left break of the chosen interval.
            let xi = {
                let indexed_breaks = indices.mapv(|i| breaks[i]);
                &xi - &indexed_breaks
            };

            // Helper to gather the coefficient column for each sample index.
            // For a block (same power across all pieces), pick column `index` from that block.
            let get_indexed_coeffs = |inds: &Array1<usize>| {
                let coeffs_by_index = |&index| coeffs.slice(s![.., index]).insert_axis(Axis(1));

                let indexed_coeffs: Vec<_> = inds.iter().map(coeffs_by_index).collect();

                concatenate(Axis(1), &indexed_coeffs).unwrap()
            };

            // Start from the highest power block, then Horner-accumulate down to constants.
            let mut values = get_indexed_coeffs(&indices);

            for _ in 1..order {
                indices += pieces; // step to the next lower-power block
                values = values * &xi + get_indexed_coeffs(&indices);
            }

            values
        }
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
        fn approximate_values(&self, xi: ArrayView1<'a, T>) -> Result<Array<T, D>> {
            let axis = self.axis.unwrap();
            let mut shape_tmp = self.y.shape().to_owned();
            shape_tmp[axis.0] = xi.len();

            let shape: D = dim_from_vec(self.y.ndim(), shape_tmp);

            // Spline evaluation is done in 2D (features x samples), then reshaped back.
            let yi_2d = self.spline.as_ref().unwrap().approximate(xi);
            let yi = from_2d(&yi_2d, shape, axis)?.to_owned();

            Ok(yi)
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

            // Optional weights must match the number of sites.
            if let Some(weights) = self.weights {
                let w_size = weights.len();

                if w_size != x_size {
                    return Err(CsapsError::InvalidInputData(format!(
                        "`weights` size ({}) is not equal to `x` size ({})",
                        w_size, x_size
                    )));
                }
            }

            // Optional smooth must be within [0, 1].
            if let Some(smooth) = self.smooth {
                validate_smooth_value(smooth)?;
            }

            Ok(())
        }

        /// Validate inputs required for evaluation.
        fn validate_approximate_param(&self, xi: ArrayView1<'a, T>) -> Result<()> {
            if xi.is_empty() {
                return Err(CsapsError::InvalidInputData(
                    "The size of `xi` vector must be greater or equal to 1".to_string(),
                ));
            }

            if self.spline.is_none() {
                return Err(CsapsError::InvalidInputData(
                    "The spline has not been computed, use `make` method before".to_string(),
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
            let two = T::from::<f64>(2.0).unwrap();
            let three = T::from::<f64>(3.0).unwrap();
            let six = T::from::<f64>(6.0).unwrap();

            let breaks = self.x;

            // Default unit weights if none provided.
            let weights_default = Array1::ones(breaks.raw_dim());
            let weights = self
                .weights
                .map(|v| v.reborrow())
                .unwrap_or_else(|| weights_default.view());

            // Site spacings.
            let dx = diff(breaks.view(), None);

            // Work on a 2D view where columns are samples along the chosen axis.
            let axis = self.axis.unwrap_or_else(|| Axis(self.y.ndim() - 1));
            self.axis = Some(axis);

            let y = to_2d(self.y.view(), axis)?;
            let dydx = diff(y.view(), Some(Axis(1))) / &dx; // first divided differences

            let pcount = breaks.len();

            // Degenerate case: just a single linear piece -> coefficients [slope, intercept].
            if pcount == 2 {
                drop(dx);
                let yi = y.slice(s![.., 0i32]).insert_axis(Axis(1));
                let coeffs = concatenate![Axis(1), dydx, yi];

                self.smooth = Some(one);
                self.spline = Some(NdSpline::new(breaks, coeffs));

                return Ok(());
            }

            let ones = |n| Array1::<T>::ones((n,));

            // Build Q^T W Q, where Q encodes first differences scaled by 1/dx, and W are data weights.
            let qtwq = {
                let qt = {
                    let odx = ones(pcount - 1) / &dx;
                    let odx_head = odx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
                    let odx_tail = odx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
                    drop(odx);
                    let odx_body = -(&odx_tail + &odx_head);
                    let diags_qt = concatenate![Axis(0), odx_head, odx_body, odx_tail];

                    // `qt` is a banded (pcount-2) x pcount matrix with offsets {0,1,2}.
                    diags(diags_qt, &[0, 1, 2], (pcount - 2, pcount))
                };

                let diags_sqrw = (ones(pcount) / weights.mapv(T::sqrt)).insert_axis(Axis(0));
                let sqrw = diags(diags_sqrw, &[0], (pcount, pcount));
                let qtw = &qt * &sqrw; // Q^T W^{1/2}
                drop(sqrw);
                drop(qt);
                let qtw_t = qtw.transpose_view();

                &qtw * &qtw_t // (Q^T W^{1/2})(W^{1/2} Q) = Q^T W Q
            };

            // Roughness penalty matrix `R` (tridiagonal over interior knots).
            let r = {
                let dx_head = dx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
                let dx_tail = dx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
                let dx_body = (&dx_tail + &dx_head) * two;
                let diags_r = concatenate![Axis(0), dx_tail, dx_body, dx_head];

                diags(diags_r, &[-1, 0, 1], (pcount - 2, pcount - 2))
            };

            // If `smooth` is not provided, use a simple trace ratio heuristic.
            let auto_smooth = || {
                let trace = |m| diagonal(m, 0).sum();
                one / (one + trace(&r) / (six * trace(&qtwq)))
            };

            let smooth = self.smooth.unwrap_or_else(auto_smooth);
            let s1 = six * (one - smooth);

            // Solve ( s1 * Q^T W Q + smooth * R ) * u = diff(dydx)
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

                solve(&a, &b)
            };

            // Recover cubic coefficients per piece in the layout expected by `NdSpline`.
            let coeffs = {
                // Pad with a zero row at top and bottom to simplify boundary formulas.
                let vpad = |arr: &Array2<T>| -> Array2<T> {
                    let pad = Array2::<T>::zeros((1, arr.shape()[1]));
                    concatenate(Axis(0), &[pad.view(), arr.view(), pad.view()]).unwrap()
                };

                let dx = dx.insert_axis(Axis(1));

                // Interpolated ordinates per knot after smoothing.
                let yi = {
                    let d1 = diff(&vpad(&usol), Some(Axis(0))) / &dx;
                    let d2 = diff(&vpad(&d1), Some(Axis(0)));

                    // FIX: Replaced sparse matrix multiplication with dense broadcasting.
                    // The matrix 'w' is diagonal with elements (1.0 / weights).
                    // We want to calculate: (s1 * W) * d2
                    // This is equivalent to scaling each row of d2 by (s1 / weights[i]).
                    
                    // 1. Calculate the scalar factor for each row
                    let scale_factors = ones(pcount) / weights * s1;
                    
                    // 2. Broadcast scale_factors (shape [N]) against d2 (shape [N, Cols]).
                    // We insert an axis to make scale_factors shape [N, 1] for correct broadcasting.
                    let wd2 = &d2 * &scale_factors.insert_axis(Axis(1));

                    drop(d1);
                    // drop(d2); // d2 is consumed by the multiplication above if not referenced, 
                                 // but here we used &d2, so we can drop it now if strict memory management is needed.

                    &y.t() - &wd2
                };
                // // Interpolated ordinates per knot after smoothing.
                // let yi = {
                //     let d1 = diff(&vpad(&usol), Some(Axis(0))) / &dx;
                //     let d2 = diff(&vpad(&d1), Some(Axis(0)));

                //     let diags_w = (ones(pcount) / weights).insert_axis(Axis(0));
                //     let w = diags(diags_w, &[0], (pcount, pcount));
                //     let wd2 = &w.map(|el| *el * s1) * &d2;

                //     drop(d1);
                //     drop(d2);

                //     &y.t() - &wd2
                // };

                // Cubic coefficients broken into blocks per power (highest->lowest).
                let c3 = vpad(&(usol * smooth));
                let c3_head = c3.slice(s![..-1, ..]);
                let c3_tail = c3.slice(s![1.., ..]);

                let p1 = diff(&c3, Some(Axis(0))) / &dx; // p^3 block
                let p2 = &c3_head * three; // p^2 block
                let p3 = diff(&yi, Some(Axis(0))) / &dx - (&c3_head * two + c3_tail) * dx; // p^1 block
                let p4 = yi.slice(s![..-1, ..]); // p^0 block

                drop(c3);

                // Stack blocks in power-descending order, then transpose to (ndim, order*pieces).
                concatenate(Axis(0), &[p1.view(), p2.view(), p3.view(), p4])
                    .unwrap()
                    .t()
                    .to_owned()
            };

            self.smooth = Some(smooth);
            self.spline = Some(NdSpline::new(breaks, coeffs));

            Ok(())
        }

        /// Create a builder from sites `x` and samples `y`.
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

        /// Attach pointwise weights (same length as `x`).
        #[allow(dead_code)]
        pub fn with_weights<W>(mut self, weights: W) -> Self
        where
            W: AsArray<'a, T>,
        {
            self.invalidate();
            self.weights = Some(weights.into());
            self
        }

        /// Set the smoothing parameter in `[0, 1]`.
        pub fn with_smooth(mut self, smooth: T) -> Self {
            self.invalidate();
            self.smooth = Some(smooth);
            self
        }

        /// Evaluate the built spline on `xi`.
        pub fn approximate<X>(&self, xi: X) -> Result<Array<T, D>>
        where
            X: AsArray<'a, T>,
        {
            let xi = xi.into();
            self.validate_approximate_param(xi)?;

            let yi = self.approximate_values(xi)?;
            Ok(yi)
        }

        /// Borrow the built `NdSpline`, if available (after `build`).
        pub fn spline(&self) -> Option<&NdSpline<'a, T>> {
            self.spline.as_ref()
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

    /// First forward difference along `axis` (default: last axis).
    fn diff<'a, T: 'a, D, V>(data: V, axis: Option<Axis>) -> Array<T, D>
    where
        T: Real<T>,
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
    /// Returns a view to avoid allocation.
    fn to_2d<'a, T: 'a, D, I>(data: I, axis: Axis) -> Result<ArrayView2<'a, T>>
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
        let numel: usize = shape.iter().product();
        let axis_size = shape[axis.0];
        let new_shape = [numel / axis_size, axis_size];

        match data_view
            .permuted_axes(axes)
            .into_shape_with_order(new_shape)
        {
            Ok(view_2d) => Ok(view_2d),
            Err(error) => Err(CsapsError::ReshapeTo2d {
                input_shape: shape,
                output_shape: new_shape.to_vec(),
                axis: axis.0,
                source: error,
            }),
        }
    }

    /// Inverse of `to_2d`: reshape `(m, n)` back to the target `shape`, placing the sample axis
    /// at the given `axis` position.
    fn from_2d<'a, T: 'a, D, S, I>(data: I, shape: S, axis: Axis) -> Result<ArrayView<'a, T, S::Dim>>
    where
        D: Dimension,
        S: IntoDimension<Dim = D>,
        I: AsArray<'a, T, Ix2>,
    {
        let shape = shape.into_dimension();
        let ndim = shape.ndim();

        // Compute the temporary shape with the sample axis at the end.
        let mut new_shape_vec = shape.slice().to_vec();
        new_shape_vec.remove(axis.0);
        new_shape_vec.push(shape[axis.0]);

        let new_shape: D = dim_from_vec(ndim, new_shape_vec.clone());
        let data_view = data.into();

        match data_view.into_shape_with_order(new_shape) {
            Ok(view_nd) => {
                // Permute axes back so that the sample axis is at `axis`.
                let mut axes_tmp: Vec<usize> = (0..ndim).collect();
                let end_axis = axes_tmp.pop().unwrap();
                axes_tmp.insert(axis.0, end_axis);

                let axes: D = dim_from_vec(ndim, axes_tmp);
                Ok(view_nd.permuted_axes(axes))
            }
            Err(error) => Err(CsapsError::ReshapeFrom2d {
                input_shape: data_view.shape().to_vec(),
                output_shape: new_shape_vec,
                axis: axis.0,
                source: error,
            }),
        }
    }

    /// Map each value in `arr` to the index of the interval in `bins` that contains it.
    /// - `bins` must be sorted ascending.
    /// - Intervals are half-open `[bin[i], bin[i+1])`, but the left edge is treated as inclusive
    ///   with an `almost::equal` fallback.
    fn digitize<'a, T: 'a, A, B>(arr: A, bins: B) -> Array1<usize>
    where
        T: Real<T>,
        A: AsArray<'a, T, Ix1>,
        B: AsArray<'a, T, Ix1>,
    {
        let arr_view = arr.into();
        let bins_view = bins.into();

        let mut indices = Array1::zeros((arr_view.len(),));
        let mut kstart: usize = 0; // optimization: next search starts from previous hit

        // Process in ascending order of values to keep `kstart` effective.
        for (i, &a) in arr_view
            .iter()
            .enumerate()
            .sorted_by(|e1, e2| e1.1.partial_cmp(e2.1).unwrap())
        {
            let mut k = kstart;

            // Linear scan over bins from the last successful position.
            for bins_win in bins_view.slice(s![kstart..]).windows(2) {
                let bl = bins_win[0];
                let br = bins_win[1];

                if (a > bl || almost::equal(a, bl)) && a < br {
                    indices[i] = k;
                    kstart = k;
                    break;
                }

                k += 1;
            }
        }

        indices
    }

    /// Create a sparse matrix from provided diagonals and offsets.
    ///
    /// - `diags` is shaped `(num_diagonals, max_len)`; each row provides a diagonal's values.
    /// - `offsets` lists the diagonal offsets (negative=below main, positive=above main).
    /// - `shape` is the resulting CSR matrix shape.
    fn diags<T>(diags: Array2<T>, offsets: &[isize], shape: Shape) -> CsMat<T>
    where
        T: Real<T>,
    {
        let (rows, cols) = shape;

        // For a given offset, compute how many elements fall within the matrix bounds and
        // the starting (i,j) indices of that diagonal.
        let numel_and_indices = |offset: isize| {
            let mut i: usize = 0;
            let mut j: usize = 0;

            if offset < 0 {
                i = offset.unsigned_abs();
            } else {
                j = offset as usize;
            }

            ((rows - i).min(cols - j), i, j)
        };

        let mut mat = TriMat::<T>::new(shape);

        for (k, &offset) in offsets.iter().enumerate() {
            let (n, i, j) = numel_and_indices(offset);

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

    /// Extract the `k`-th diagonal of a sparse matrix (CSR or CSC) as a dense 1-D array.
    fn diagonal<T>(m: &CsMat<T>, k: isize) -> Array1<T>
    where
        T: Real<T>,
    {
        let (rows, cols) = m.shape();

        if m.is_csr() {
            diagonal_csr(k, (rows, cols), m.indptr(), m.indices(), m.data())
        } else {
            // For CSC we can reuse the CSR routine by swapping shape and flipping `k`.
            diagonal_csr(-k, (cols, rows), m.indptr(), m.indices(), m.data())
        }
    }

    /// CSR implementation of `diagonal`.
    fn diagonal_csr<T>(
        k: isize,
        shape: Shape,
        indptr: IndPtrBase<usize, &[usize]>,
        indices: &[usize],
        data: &[T],
    ) -> Array1<T>
    where
        T: Real<T>,
    {
        let (rows, cols) = shape;

        if k <= -(rows as isize) || k >= cols as isize {
            panic!("k ({}) exceeds matrix dimensions {:?}", k, shape);
        }

        let first_row = if k >= 0 { 0 } else { (-k) as usize };
        let first_col = if k >= 0 { k as usize } else { 0 };

        let diag_size = (rows - first_row).min(cols - first_col);
        let mut diag = Array1::<T>::zeros((diag_size,));

        for i in 0..diag_size {
            let row = first_row + i;
            let col = first_col + i;
            let row = indptr.outer_inds_sz(row);

            let mut diag_value = T::zero();

            for j in row.start..row.end {
                if indices[j] == col {
                    diag_value += data[j];
                }
            }

            diag[i] = diag_value;
        }

        diag
    }

    /// Solve `A * X = B` where `A` is sparse (CSR), `B` is dense with column RHS.
    /// Uses LDL^T factorization from `sprs_ldl`.
    fn solve<T>(a: &CsMat<T>, b: &Array2<T>) -> Array2<T>
    where
        T: Real<T>,
    {
        let mut x = Array2::<T>::zeros(b.raw_dim());

        let b_col_iter = b.axis_iter(Axis(1));
        let x_col_iter = x.axis_iter_mut(Axis(1));

        for (b_col, mut x_col) in b_col_iter.zip(x_col_iter) {
            let xi = {
                let x_vec = if b_col.len() > 1 {
                    let ldl = LdlNumeric::new(a.view()).unwrap();
                    let b_vec = Vec::from_iter(b_col.iter().cloned());
                    ldl.solve(&b_vec)
                } else {
                    // 1x1 case: avoid the factorization overhead and handle directly.
                    vec![b_col[0] / a.to_dense()[[0, 0]]]
                };

                Array1::from(x_vec)
            };

            x_col.zip_mut_with(&xi, |v1, v2| *v1 = *v2);
        }

        x
    }

    /// Errors surfaced by this module.
    #[derive(Error, Debug)]
    pub enum CsapsError {
        #[error("Invalid input: {0}")]
        InvalidInputData(String),

        #[error("Cannot reshape 2-d array with shape {input_shape:?} \
                to {}-d array with shape {output_shape:?} by axis {axis}. Error: {source}",
                output_shape.len())]
        ReshapeFrom2d {
            input_shape: Vec<usize>,
            output_shape: Vec<usize>,
            axis: usize,
            #[source]
            source: ShapeError,
        },

        #[error("Cannot reshape {}-d array with shape {input_shape:?} by axis {axis} \
                to 2-d array with shape {output_shape:?}. Error: {source}",
                input_shape.len())]
        ReshapeTo2d {
            input_shape: Vec<usize>,
            output_shape: Vec<usize>,
            axis: usize,
            #[source]
            source: ShapeError,
        },
    }

    /// Ensure `x` is strictly increasing with no almost-equal neighbors.
    fn validate_data_sites<T>(x: ArrayView1<T>) -> Result<()>
    where
        T: Real<T>,
    {
        for w in x.windows(2) {
            let e1 = w[0];
            let e2 = w[1];
            if e2 < e1 || e2.almost_equals(e1) {
                return Err(CsapsError::InvalidInputData(
                    "Data site values must satisfy the condition: x1 < x2 < ... < xN".to_string(),
                ));
            }
        }

        Ok(())
    }

    /// Validate that `smooth` lies in `[0, 1]`.
    fn validate_smooth_value<T>(smooth: T) -> Result<()>
    where
        T: Real<T>,
    {
        if smooth < T::zero() || smooth > T::one() {
            return Err(CsapsError::InvalidInputData(format!(
                "`smooth` value must be in range 0..1, given {:?}",
                smooth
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
        dim.as_array_view_mut().iter_mut().set_from(dimv);
        dim
    }

    // use almost::AlmostEqual;
    // use itertools::Itertools;
    // use ndarray::NdFloat;
    // use ndarray::ShapeError;
    // use ndarray::{Array, Array2, ArrayView, ArrayView1, ArrayView2, AsArray, Axis, Dimension};
    // use ndarray::{IntoDimension, Slice};
    // use ndarray::{concatenate, prelude::*, s};
    // use num_traits::{Float, MulAdd, Num};
    // use std::iter::FromIterator;
    // use std::ops::{Add, Mul};
    // use thiserror::Error;

    // use sprs::{CsMat, IndPtrBase, Shape, TriMat};
    // use sprs_ldl::LdlNumeric;

    // type Result<T> = std::result::Result<T, CsapsError>;

    // #[derive(Debug)]
    // pub struct NdSpline<'a, T>
    // where
    //     T: Real<T>,
    // {
    //     ndim: usize,

    //     order: usize,

    //     pieces: usize,

    //     breaks: ArrayView1<'a, T>,

    //     coeffs: Array2<T>,
    // }

    // impl<'a, T> NdSpline<'a, T>
    // where
    //     T: Real<T>,
    // {
    //     pub fn new(breaks: ArrayView1<'a, T>, coeffs: Array2<T>) -> NdSpline<'a, T> {
    //         let c_shape = coeffs.shape();
    //         let ndim = c_shape[0];
    //         let pieces = breaks.len() - 1;
    //         let order = c_shape[1] / pieces;

    //         NdSpline {
    //             ndim,
    //             order,
    //             pieces,
    //             breaks,
    //             coeffs,
    //         }
    //     }

    //     /// Returns the first derivative spline.
    //     ///
    //     /// If the original spline has order `k` (e.g. `k=4` for cubic),
    //     /// the derivative has order `k-1`. Coefficients are scaled by the
    //     /// corresponding polynomial degree within each piece.
    //     pub fn derivate(&'a self) -> NdSpline<'a, T> {
    //         let order = self.order();
    //         assert!(order >= 2, "need order >= 2 to take a derivative");

    //         let pieces = self.pieces();
    //         let ndim = self.ndim();

    //         let c = self.coeffs(); // shape: (ndim, order * pieces)
    //         let mut dc = Array2::<T>::zeros((ndim, (order - 1) * pieces));

    //         // For each power block r (0..order-2), scale by (order-1-r)
    //         // and copy the corresponding piecewise block.
    //         for r in 0..(order - 1) {
    //             let factor = T::from::<f64>((order - 1 - r) as f64).unwrap();
    //             let src = c.slice(s![.., r * pieces..(r + 1) * pieces]);
    //             let mut dst = dc.slice_mut(s![.., r * pieces..(r + 1) * pieces]);
    //             dst.assign(&(&src * factor));
    //         }

    //         NdSpline::new(self.breaks(), dc)
    //     }

    //     pub fn ndim(&self) -> usize {
    //         self.ndim
    //     }

    //     pub fn order(&self) -> usize {
    //         self.order
    //     }

    //     pub fn pieces(&self) -> usize {
    //         self.pieces
    //     }

    //     pub fn breaks(&self) -> ArrayView1<'_, T> {
    //         self.breaks.view()
    //     }

    //     pub fn coeffs(&self) -> ArrayView2<'_, T> {
    //         self.coeffs.view()
    //     }

    //     pub fn approximate(&self, xi: ArrayView1<'a, T>) -> Array2<T> {
    //         Self::approximate_spline(
    //             self.order,
    //             self.pieces,
    //             self.breaks.view(),
    //             self.coeffs.view(),
    //             xi,
    //         )
    //     }

    //     fn approximate_spline(
    //         order: usize,
    //         pieces: usize,
    //         breaks: ArrayView1<'_, T>,
    //         coeffs: ArrayView2<'_, T>,
    //         xi: ArrayView1<'a, T>,
    //     ) -> Array2<T> {
    //         let edges = {
    //             let mesh = breaks.slice(s![1 as i32..-1]);
    //             let one = Array1::<T>::ones((1,));
    //             let left_bound = &one * T::neg_infinity();
    //             let right_bound = &one * T::infinity();

    //             concatenate![Axis(0), left_bound, mesh, right_bound]
    //         };

    //         let mut indices = digitize(&xi, &edges);

    //         let xi = {
    //             let indexed_breaks = indices.mapv(|i| breaks[i]);
    //             &xi - &indexed_breaks
    //         };

    //         let get_indexed_coeffs = |inds: &Array1<usize>| {
    //             let coeffs_by_index = |&index| coeffs.slice(s![.., index]).insert_axis(Axis(1));

    //             let indexed_coeffs: Vec<_> = inds.iter().map(coeffs_by_index).collect();

    //             concatenate(Axis(1), &indexed_coeffs).unwrap()
    //         };

    //         let mut values = get_indexed_coeffs(&indices);

    //         for _ in 1..order {
    //             indices += pieces;
    //             values = values * &xi + get_indexed_coeffs(&indices);
    //         }

    //         values
    //     }
    // }

    // pub trait Real<T>:
    //     Num
    //     + NdFloat
    //     + Default
    //     + AlmostEqual
    //     + Float
    //     + for<'r> std::ops::DivAssign<&'r T>
    //     + MulAdd<Output = T>
    // {
    // }
    // pub trait RealRef<S, T>: Add<S, Output = T> + Mul<S, Output = T> {}

    // impl Real<f32> for f32 {}
    // impl Real<f64> for f64 {}

    // impl RealRef<&f32, f32> for &f32 {}
    // impl RealRef<&f64, f64> for &f64 {}

    // pub struct CubicSmoothingSpline<'a, T, D>
    // where
    //     T: Real<T>,
    //     for<'r> &'r T: RealRef<&'r T, T>,
    //     D: Dimension,
    // {
    //     x: ArrayView1<'a, T>,

    //     y: ArrayView<'a, T, D>,

    //     axis: Option<Axis>,

    //     weights: Option<ArrayView1<'a, T>>,

    //     smooth: Option<T>,

    //     spline: Option<NdSpline<'a, T>>,
    // }

    // impl<'a, T, D> CubicSmoothingSpline<'a, T, D>
    // where
    //     T: Real<T>,
    //     for<'r> &'r T: RealRef<&'r T, T>,
    //     D: Dimension,
    // {
    //     fn approximate_values(&self, xi: ArrayView1<'a, T>) -> Result<Array<T, D>> {
    //         let axis = self.axis.unwrap();
    //         let mut shape_tmp = self.y.shape().to_owned();
    //         shape_tmp[axis.0] = xi.len();

    //         let shape: D = dim_from_vec(self.y.ndim(), shape_tmp);

    //         let yi_2d = self.spline.as_ref().unwrap().approximate(xi);
    //         let yi = from_2d(&yi_2d, shape, axis)?.to_owned();

    //         Ok(yi)
    //     }

    //     fn validate_build_param(&self) -> Result<()> {
    //         let x_size = self.x.len();

    //         if x_size < 2 {
    //             return Err(CsapsError::InvalidInputData(
    //                 "The size of data vectors must be greater or equal to 2".to_string(),
    //             ));
    //         }

    //         validate_data_sites(self.x)?;

    //         if self.y.ndim() == 0 {
    //             return Err(CsapsError::InvalidInputData(
    //                 "`y` has zero dimensionality".to_string(),
    //             ));
    //         }

    //         let default_axis = Axis(self.y.ndim() - 1);
    //         let axis = self.axis.unwrap_or(default_axis);

    //         if axis > default_axis {
    //             return Err(CsapsError::InvalidInputData(format!(
    //                 "`axis` value ({}) is out of bounds `y` dimensionality ({})",
    //                 axis.0,
    //                 self.y.ndim()
    //             )));
    //         }

    //         let y_size = self.y.len_of(axis);

    //         if x_size != y_size {
    //             return Err(CsapsError::InvalidInputData(format!(
    //                 "The shape[{}] ({}) of `y` data is not equal to `x` size ({})",
    //                 axis.0, y_size, x_size
    //             )));
    //         }

    //         if let Some(weights) = self.weights {
    //             let w_size = weights.len();

    //             if w_size != x_size {
    //                 return Err(CsapsError::InvalidInputData(format!(
    //                     "`weights` size ({}) is not equal to `x` size ({})",
    //                     w_size, x_size
    //                 )));
    //             }
    //         }

    //         if let Some(smooth) = self.smooth {
    //             validate_smooth_value(smooth)?;
    //         }

    //         Ok(())
    //     }

    //     fn validate_approximate_param(&self, xi: ArrayView1<'a, T>) -> Result<()> {
    //         if xi.is_empty() {
    //             return Err(CsapsError::InvalidInputData(
    //                 "The size of `xi` vector must be greater or equal to 1".to_string(),
    //             ));
    //         }

    //         if self.spline.is_none() {
    //             return Err(CsapsError::InvalidInputData(
    //                 "The spline has not been computed, use `make` method before".to_string(),
    //             ));
    //         }

    //         Ok(())
    //     }

    //     fn build_spline(&mut self) -> Result<()> {
    //         let one = T::one();
    //         let two = T::from::<f64>(2.0).unwrap();
    //         let three = T::from::<f64>(3.0).unwrap();
    //         let six = T::from::<f64>(6.0).unwrap();

    //         let breaks = self.x;

    //         let weights_default = Array1::ones(breaks.raw_dim());
    //         let weights = self
    //             .weights
    //             .map(|v| v.reborrow())
    //             .unwrap_or_else(|| weights_default.view());

    //         let dx = diff(breaks.view(), None);

    //         let axis = self.axis.unwrap_or_else(|| Axis(self.y.ndim() - 1));
    //         self.axis = Some(axis);

    //         let y = to_2d(self.y.view(), axis)?;
    //         let dydx = diff(y.view(), Some(Axis(1))) / &dx;

    //         let pcount = breaks.len();

    //         if pcount == 2 {
    //             drop(dx);
    //             let yi = y.slice(s![.., 0i32]).insert_axis(Axis(1));
    //             let coeffs = concatenate![Axis(1), dydx, yi];

    //             self.smooth = Some(one);
    //             self.spline = Some(NdSpline::new(breaks, coeffs));

    //             return Ok(());
    //         }

    //         let ones = |n| Array1::<T>::ones((n,));

    //         let qtwq = {
    //             let qt = {
    //                 let odx = ones(pcount - 1) / &dx;
    //                 let odx_head = odx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
    //                 let odx_tail = odx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
    //                 drop(odx);
    //                 let odx_body = -(&odx_tail + &odx_head);
    //                 let diags_qt = concatenate![Axis(0), odx_head, odx_body, odx_tail];

    //                 diags(diags_qt, &[0, 1, 2], (pcount - 2, pcount))
    //             };

    //             let diags_sqrw = (ones(pcount) / weights.mapv(T::sqrt)).insert_axis(Axis(0));
    //             let sqrw = diags(diags_sqrw, &[0], (pcount, pcount));
    //             let qtw = &qt * &sqrw;
    //             drop(sqrw);
    //             drop(qt);
    //             let qtw_t = qtw.transpose_view();

    //             &qtw * &qtw_t
    //         };

    //         let r = {
    //             let dx_head = dx.slice(s![..-1]).insert_axis(Axis(0)).into_owned();
    //             let dx_tail = dx.slice(s![1i32..]).insert_axis(Axis(0)).into_owned();
    //             let dx_body = (&dx_tail + &dx_head) * two;
    //             let diags_r = concatenate![Axis(0), dx_tail, dx_body, dx_head];

    //             diags(diags_r, &[-1, 0, 1], (pcount - 2, pcount - 2))
    //         };

    //         let auto_smooth = || {
    //             let trace = |m| diagonal(m, 0).sum();
    //             one / (one + trace(&r) / (six * trace(&qtwq)))
    //         };

    //         let smooth = self.smooth.unwrap_or_else(auto_smooth);
    //         let s1 = six * (one - smooth);

    //         let usol = {
    //             let a = {
    //                 let a1 = qtwq.map(|el| *el * s1);
    //                 let a2 = r.map(|el| *el * smooth);

    //                 drop(qtwq);
    //                 drop(r);

    //                 &a1 + &a2
    //             };

    //             let b = diff(&dydx, Some(Axis(1))).t().to_owned();
    //             drop(dydx);

    //             solve(&a, &b)
    //         };

    //         let coeffs = {
    //             let vpad = |arr: &Array2<T>| -> Array2<T> {
    //                 let pad = Array2::<T>::zeros((1, arr.shape()[1]));
    //                 concatenate(Axis(0), &[pad.view(), arr.view(), pad.view()]).unwrap()
    //             };

    //             let dx = dx.insert_axis(Axis(1));

    //             let yi = {
    //                 let d1 = diff(&vpad(&usol), Some(Axis(0))) / &dx;
    //                 let d2 = diff(&vpad(&d1), Some(Axis(0)));

    //                 let diags_w = (ones(pcount) / weights).insert_axis(Axis(0));
    //                 let w = diags(diags_w, &[0], (pcount, pcount));
    //                 let wd2 = &w.map(|el| *el * s1) * &d2;

    //                 drop(d1);
    //                 drop(d2);

    //                 &y.t() - &wd2
    //             };

    //             let c3 = vpad(&(usol * smooth));
    //             let c3_head = c3.slice(s![..-1, ..]);
    //             let c3_tail = c3.slice(s![1.., ..]);

    //             let p1 = diff(&c3, Some(Axis(0))) / &dx;
    //             let p2 = &c3_head * three;
    //             let p3 = diff(&yi, Some(Axis(0))) / &dx - (&c3_head * two + c3_tail) * dx;
    //             let p4 = yi.slice(s![..-1, ..]);

    //             drop(c3);

    //             concatenate(Axis(0), &[p1.view(), p2.view(), p3.view(), p4])
    //                 .unwrap()
    //                 .t()
    //                 .to_owned()
    //         };

    //         self.smooth = Some(smooth);
    //         self.spline = Some(NdSpline::new(breaks, coeffs));

    //         Ok(())
    //     }

    //     pub fn new<X, Y>(x: X, y: Y) -> Self
    //     where
    //         X: AsArray<'a, T>,
    //         Y: AsArray<'a, T, D>,
    //     {
    //         CubicSmoothingSpline {
    //             x: x.into(),
    //             y: y.into(),
    //             axis: None,
    //             weights: None,
    //             smooth: None,
    //             spline: None,
    //         }
    //     }

    //     #[allow(dead_code)]
    //     pub fn with_weights<W>(mut self, weights: W) -> Self
    //     where
    //         W: AsArray<'a, T>,
    //     {
    //         self.invalidate();
    //         self.weights = Some(weights.into());
    //         self
    //     }

    //     pub fn with_smooth(mut self, smooth: T) -> Self {
    //         self.invalidate();
    //         self.smooth = Some(smooth);
    //         self
    //     }

    //     pub fn approximate<X>(&self, xi: X) -> Result<Array<T, D>>
    //     where
    //         X: AsArray<'a, T>,
    //     {
    //         let xi = xi.into();
    //         self.validate_approximate_param(xi)?;

    //         let yi = self.approximate_values(xi)?;
    //         Ok(yi)
    //     }

    //     pub fn spline(&self) -> Option<&NdSpline<'a, T>> {
    //         self.spline.as_ref()
    //     }

    //     fn invalidate(&mut self) {
    //         self.spline = None;
    //     }

    //     pub fn build(mut self) -> Result<Self> {
    //         self.validate_build_param()?;
    //         self.build_spline()?;
    //         Ok(self)
    //     }
    // }

    // fn diff<'a, T: 'a, D, V>(data: V, axis: Option<Axis>) -> Array<T, D>
    // where
    //     T: Real<T>,
    //     D: Dimension,
    //     V: AsArray<'a, T, D>,
    // {
    //     let data_view = data.into();
    //     let axis = axis.unwrap_or_else(|| Axis(data_view.ndim() - 1));

    //     let head = data_view.slice_axis(axis, Slice::from(..-1));
    //     let tail = data_view.slice_axis(axis, Slice::from(1..));

    //     &tail - &head
    // }

    // fn to_2d<'a, T: 'a, D, I>(data: I, axis: Axis) -> Result<ArrayView2<'a, T>>
    // where
    //     D: Dimension,
    //     I: AsArray<'a, T, D>,
    // {
    //     let data_view = data.into();
    //     let ndim = data_view.ndim();

    //     let mut axes_tmp: Vec<usize> = (0..ndim).collect();
    //     axes_tmp.remove(axis.0);
    //     axes_tmp.push(axis.0);

    //     let axes: D = dim_from_vec(ndim, axes_tmp);

    //     let shape = data_view.shape().to_vec();
    //     let numel: usize = shape.iter().product();
    //     let axis_size = shape[axis.0];
    //     let new_shape = [numel / axis_size, axis_size];

    //     match data_view
    //         .permuted_axes(axes)
    //         .into_shape_with_order(new_shape)
    //     {
    //         Ok(view_2d) => Ok(view_2d),
    //         Err(error) => Err(CsapsError::ReshapeTo2d {
    //             input_shape: shape,
    //             output_shape: new_shape.to_vec(),
    //             axis: axis.0,
    //             source: error,
    //         }),
    //     }
    // }

    // fn from_2d<'a, T: 'a, D, S, I>(data: I, shape: S, axis: Axis) -> Result<ArrayView<'a, T, S::Dim>>
    // where
    //     D: Dimension,
    //     S: IntoDimension<Dim = D>,
    //     I: AsArray<'a, T, Ix2>,
    // {
    //     let shape = shape.into_dimension();
    //     let ndim = shape.ndim();

    //     let mut new_shape_vec = shape.slice().to_vec();
    //     new_shape_vec.remove(axis.0);
    //     new_shape_vec.push(shape[axis.0]);

    //     let new_shape: D = dim_from_vec(ndim, new_shape_vec.clone());
    //     let data_view = data.into();

    //     match data_view.into_shape_with_order(new_shape) {
    //         Ok(view_nd) => {
    //             let mut axes_tmp: Vec<usize> = (0..ndim).collect();
    //             let end_axis = axes_tmp.pop().unwrap();
    //             axes_tmp.insert(axis.0, end_axis);

    //             let axes: D = dim_from_vec(ndim, axes_tmp);
    //             Ok(view_nd.permuted_axes(axes))
    //         }
    //         Err(error) => Err(CsapsError::ReshapeFrom2d {
    //             input_shape: data_view.shape().to_vec(),
    //             output_shape: new_shape_vec,
    //             axis: axis.0,
    //             source: error,
    //         }),
    //     }
    // }

    // fn digitize<'a, T: 'a, A, B>(arr: A, bins: B) -> Array1<usize>
    // where
    //     T: Real<T>,
    //     A: AsArray<'a, T, Ix1>,
    //     B: AsArray<'a, T, Ix1>,
    // {
    //     let arr_view = arr.into();
    //     let bins_view = bins.into();

    //     let mut indices = Array1::zeros((arr_view.len(),));
    //     let mut kstart: usize = 0;

    //     for (i, &a) in arr_view
    //         .iter()
    //         .enumerate()
    //         .sorted_by(|e1, e2| e1.1.partial_cmp(e2.1).unwrap())
    //     {
    //         let mut k = kstart;

    //         for bins_win in bins_view.slice(s![kstart..]).windows(2) {
    //             let bl = bins_win[0];
    //             let br = bins_win[1];

    //             if (a > bl || almost::equal(a, bl)) && a < br {
    //                 indices[i] = k;
    //                 kstart = k;
    //                 break;
    //             }

    //             k += 1;
    //         }
    //     }

    //     indices
    // }

    // fn diags<T>(diags: Array2<T>, offsets: &[isize], shape: Shape) -> CsMat<T>
    // where
    //     T: Real<T>,
    // {
    //     let (rows, cols) = shape;

    //     let numel_and_indices = |offset: isize| {
    //         let mut i: usize = 0;
    //         let mut j: usize = 0;

    //         if offset < 0 {
    //             i = offset.unsigned_abs();
    //         } else {
    //             j = offset as usize;
    //         }

    //         ((rows - i).min(cols - j), i, j)
    //     };

    //     let mut mat = TriMat::<T>::new(shape);

    //     for (k, &offset) in offsets.iter().enumerate() {
    //         let (n, i, j) = numel_and_indices(offset);

    //         let diag_row = diags.row(k);

    //         let row_head = || diag_row.slice(s![..n]);
    //         let row_tail = || diag_row.slice(s![-(n as isize)..]);

    //         let diag = if offset >= 0 {
    //             if rows >= cols { row_tail() } else { row_head() }
    //         } else if rows >= cols {
    //             row_head()
    //         } else {
    //             row_tail()
    //         };

    //         for l in 0..n {
    //             mat.add_triplet(l + i, l + j, diag[l]);
    //         }
    //     }

    //     mat.to_csr()
    // }

    // fn diagonal<T>(m: &CsMat<T>, k: isize) -> Array1<T>
    // where
    //     T: Real<T>,
    // {
    //     let (rows, cols) = m.shape();

    //     if m.is_csr() {
    //         diagonal_csr(k, (rows, cols), m.indptr(), m.indices(), m.data())
    //     } else {
    //         diagonal_csr(-k, (cols, rows), m.indptr(), m.indices(), m.data())
    //     }
    // }

    // fn diagonal_csr<T>(
    //     k: isize,
    //     shape: Shape,
    //     indptr: IndPtrBase<usize, &[usize]>,
    //     indices: &[usize],
    //     data: &[T],
    // ) -> Array1<T>
    // where
    //     T: Real<T>,
    // {
    //     let (rows, cols) = shape;

    //     if k <= -(rows as isize) || k >= cols as isize {
    //         panic!("k ({}) exceeds matrix dimensions {:?}", k, shape);
    //     }

    //     let first_row = if k >= 0 { 0 } else { (-k) as usize };
    //     let first_col = if k >= 0 { k as usize } else { 0 };

    //     let diag_size = (rows - first_row).min(cols - first_col);
    //     let mut diag = Array1::<T>::zeros((diag_size,));

    //     for i in 0..diag_size {
    //         let row = first_row + i;
    //         let col = first_col + i;
    //         let row = indptr.outer_inds_sz(row);

    //         let mut diag_value = T::zero();

    //         for j in row.start..row.end {
    //             if indices[j] == col {
    //                 diag_value += data[j];
    //             }
    //         }

    //         diag[i] = diag_value;
    //     }

    //     diag
    // }

    // fn solve<T>(a: &CsMat<T>, b: &Array2<T>) -> Array2<T>
    // where
    //     T: Real<T>,
    // {
    //     let mut x = Array2::<T>::zeros(b.raw_dim());

    //     let b_col_iter = b.axis_iter(Axis(1));
    //     let x_col_iter = x.axis_iter_mut(Axis(1));

    //     for (b_col, mut x_col) in b_col_iter.zip(x_col_iter) {
    //         let xi = {
    //             let x_vec = if b_col.len() > 1 {
    //                 let ldl = LdlNumeric::new(a.view()).unwrap();
    //                 let b_vec = Vec::from_iter(b_col.iter().cloned());
    //                 ldl.solve(&b_vec)
    //             } else {
    //                 vec![b_col[0] / a.to_dense()[[0, 0]]]
    //             };

    //             Array1::from(x_vec)
    //         };

    //         x_col.zip_mut_with(&xi, |v1, v2| *v1 = *v2);
    //     }

    //     x
    // }

    // #[derive(Error, Debug)]
    // pub enum CsapsError {
    //     #[error("Invalid input: {0}")]
    //     InvalidInputData(String),

    //     #[error("Cannot reshape 2-d array with shape {input_shape:?} \
    //              to {}-d array with shape {output_shape:?} by axis {axis}. Error: {source}",
    //             output_shape.len())]
    //     ReshapeFrom2d {
    //         input_shape: Vec<usize>,
    //         output_shape: Vec<usize>,
    //         axis: usize,
    //         #[source]
    //         source: ShapeError,
    //     },

    //     #[error("Cannot reshape {}-d array with shape {input_shape:?} by axis {axis} \
    //              to 2-d array with shape {output_shape:?}. Error: {source}",
    //             input_shape.len())]
    //     ReshapeTo2d {
    //         input_shape: Vec<usize>,
    //         output_shape: Vec<usize>,
    //         axis: usize,
    //         #[source]
    //         source: ShapeError,
    //     },
    // }

    // fn validate_data_sites<T>(x: ArrayView1<T>) -> Result<()>
    // where
    //     T: Real<T>,
    // {
    //     for w in x.windows(2) {
    //         let e1 = w[0];
    //         let e2 = w[1];
    //         if e2 < e1 || e2.almost_equals(e1) {
    //             return Err(CsapsError::InvalidInputData(
    //                 "Data site values must satisfy the condition: x1 < x2 < ... < xN".to_string(),
    //             ));
    //         }
    //     }

    //     Ok(())
    // }

    // fn validate_smooth_value<T>(smooth: T) -> Result<()>
    // where
    //     T: Real<T>,
    // {
    //     if smooth < T::zero() || smooth > T::one() {
    //         return Err(CsapsError::InvalidInputData(format!(
    //             "`smooth` value must be in range 0..1, given {:?}",
    //             smooth
    //         )));
    //     }

    //     Ok(())
    // }

    // fn dim_from_vec<D>(ndim: usize, dimv: Vec<usize>) -> D
    // where
    //     D: Dimension,
    // {
    //     let mut dim = D::zeros(ndim);
    //     dim.as_array_view_mut().iter_mut().set_from(dimv);
    //     dim
    // }
