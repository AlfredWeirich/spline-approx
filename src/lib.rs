//! Natural cubic smoothing splines in piecewise-polynomial (`PP`) form on top of `ndarray`.
//!
//! This crate provides:
//! - [`CubicSmoothingSpline`]: a builder for fitting weighted or unweighted 1-D and N-D natural
//!   cubic smoothing splines along any array axis,
//! - [`NdSpline`]: a lifetime-free, owned (`Send + Sync + 'static`) piecewise-polynomial spline
//!   supporting fast 1-D ([`NdSpline::eval_1d`], zero-allocation [`NdSpline::eval_point`]) and
//!   N-D ([`NdSpline::approximate`], [`NdSpline::try_approximate`],
//!   [`NdSpline::eval_point_into`]) evaluation, exact polynomial differentiation
//!   ([`NdSpline::differentiate`], [`NdSpline::differentiate_n`]), antiderivatives
//!   ([`NdSpline::antiderivative`]) and direct definite integrals ([`NdSpline::integrate`],
//!   [`NdSpline::integrate_1d`]),
//! - [`GridCubicSmoothingSpline`] and [`GridSpline`]: tensor-product natural cubic smoothing
//!   splines on 2-D surfaces (`z = S(x, y)`), 3-D volumes (`v = S(x, y, z)`), and general N-D
//!   rectilinear grids with per-axis smoothing, per-axis weights, zero-allocation point queries
//!   ([`GridSpline::eval_point`], [`GridSpline::eval_point_nd`]), exact partial derivatives
//!   ([`GridSpline::differentiate_axis`], [`GridSpline::differentiate_axis_n`]), axis
//!   antiderivatives ([`GridSpline::antiderivative_axis`]), and exact box integration
//!   ([`GridSpline::integrate`], [`GridSpline::integrate_2d`]),
//! - [`SplineError`] (also aliased as [`CsapsError`]): structured error reporting for validation,
//!   reshaping, and numerical solver failures.
//!
//! ## Mathematical Formulation
//!
//! Given strictly increasing sites *x*<sub>0</sub> < *x*<sub>1</sub> < … < *x*<sub>*N*−1</sub>,
//! sample values *y*<sub>*i*</sub>, strictly positive weights *w*<sub>*i*</sub> > 0, and a smoothing
//! parameter *p* ∈ [0, 1], [`CubicSmoothingSpline`] computes the natural cubic spline *S* minimizing:
//!
//! ```text
//! p · ∑ (i = 0..N-1) w_i · (y_i - S(x_i))²  +  (1 - p) · ∫[x_0 .. x_{N-1}] (S''(t))² dt
//! ```
//!
//! - `smooth = 1.0` yields exact natural cubic spline interpolation (`S(x_i) = y_i`, `S''(x_0) = S''(x_{N-1}) = 0`).
//! - `smooth = 0.0` yields weighted linear least-squares regression (solved directly in `O(N)`).
//! - Omitting `smooth` selects *p* automatically via the `csaps` trace-ratio heuristic.
//!
//! Internally, the tridiagonal/pentadiagonal normal equations are solved in `O(N)` time using a
//! dedicated symmetric pentadiagonal `L D L^T` factorization with no external sparse-matrix crates.
//!
//! > **Note on scale:** For `0 < smooth < 1`, the balance between data fidelity and curvature
//! > penalty depends on the numerical scale of `x` and `weights`.
//!
//! ## Input Requirements
//!
//! By default the data sites `x` must be finite and strictly increasing; anything else is reported
//! as a [`SplineError`]. Call [`CubicSmoothingSpline::with_sorting`] to accept unsorted sites and
//! to merge duplicated sites into one weight-averaged sample automatically.
//!
//! ## Evaluation Semantics: Lenient vs. Strict
//!
//! The crate offers two families of evaluators that deliberately treat invalid query sites `xi`
//! differently:
//!
//! | Evaluator | Kind | Empty `xi` | `NaN` in `xi` | `±Inf` in `xi` |
//! | :--- | :--- | :--- | :--- | :--- |
//! | [`NdSpline::approximate`] | lenient, infallible | shape `(ndim, 0)` | `NaN` in that column | evaluated, usually non-finite |
//! | [`NdSpline::try_approximate`], [`NdSpline::eval_1d`], [`NdSpline::eval_point`], [`NdSpline::eval_point_into`] | strict | [`SplineError::EmptyEvaluationSites`] | [`SplineError::NonFiniteInput`] | [`SplineError::NonFiniteInput`] |
//! | [`CubicSmoothingSpline::approximate`], [`CubicSmoothingSpline::eval_1d`], [`CubicSmoothingSpline::eval_point`] | strict | same as above | same as above | same as above |
//! | [`GridSpline::approximate`], [`GridSpline::eval_2d`], [`GridSpline::eval_point`], [`GridSpline::eval_point_nd`] | strict | same as above | same as above | same as above |
//!
//! Use the lenient evaluator in hot loops where `NaN` should simply propagate (for example when
//! plotting data with gaps); use the strict ones at API boundaries where bad input should be
//! reported.
//!
//! ## Quickstart
//!
//! ### 1-D Smoothing with `fit()` and `eval_1d()`
//! ```
//! use spline_approx::CubicSmoothingSpline;
//!
//! let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
//! let y = vec![0.0_f64, 0.9, 1.8, 3.1, 3.9];
//!
//! let spline = CubicSmoothingSpline::new(&x, &y)
//!     .with_smooth(0.85)
//!     .fit()?;
//!
//! let xi = vec![0.5, 1.5, 2.5, 3.5];
//! let yi = spline.eval_1d(&xi)?;
//! assert_eq!(yi.len(), 4);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```
//!
//! ### Multi-Dimensional Fitting Along Any Axis & Owned `NdSpline`
//! ```
//! use ndarray::{array, Axis};
//! use spline_approx::{CubicSmoothingSpline, NdSpline};
//!
//! fn fit_and_return() -> spline_approx::Result<NdSpline<f64>> {
//!     let x = array![0.0, 1.0, 2.0, 3.0];
//!     // 2 curves stored column-wise: samples along Axis(0)
//!     let y = array![
//!         [0.0, 1.0],
//!         [1.0, 2.0],
//!         [4.0, 5.0],
//!         [9.0, 10.0],
//!     ];
//!
//!     CubicSmoothingSpline::new(&x, &y)
//!         .with_axis(Axis(0))
//!         .with_smooth(1.0)
//!         .fit()
//! }
//!
//! let spline = fit_and_return()?;
//! let deriv = spline.differentiate();
//! let dy = deriv.try_approximate(&[1.5])?;
//! assert_eq!(dy.shape(), &[2, 1]);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```
//!
//! ### 2-D Surface / N-D Rectilinear Grid Smoothing
//! ```
//! use ndarray::{Array1, Array2, Axis};
//! use spline_approx::GridCubicSmoothingSpline;
//!
//! let x = Array1::linspace(-2.0_f64, 2.0, 12);
//! let y = Array1::linspace(-2.0_f64, 2.0, 14);
//! let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
//!     (-0.4 * (x[i] * x[i] + y[j] * y[j])).exp()
//! });
//!
//! let surface = GridCubicSmoothingSpline::new([&x, &y], &z)
//!     .with_smooth(0.85)
//!     .fit()?;
//!
//! let xi = Array1::linspace(-2.0_f64, 2.0, 40);
//! let yi = Array1::linspace(-2.0_f64, 2.0, 40);
//! let zi = surface.eval_2d(&xi, &yi)?;
//! assert_eq!(zi.shape(), &[40, 40]);
//!
//! let dz_dx = surface.differentiate_axis(Axis(0))?;
//! let slope_at_origin = dz_dx.eval_point(0.0, 0.0)?;
//! assert!(slope_at_origin.abs() < 1e-10);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```
//!
//! ### Unsorted / Duplicated Sites, Derivatives & Integrals
//! ```
//! use spline_approx::CubicSmoothingSpline;
//!
//! // Measurements arrive in arbitrary order and x = 2.0 was measured twice.
//! let x = [2.0_f64, 0.0, 3.0, 2.0, 1.0, 4.0];
//! let y = [4.1_f64, 0.0, 9.2, 3.9, 1.1, 15.8];
//!
//! let spline = CubicSmoothingSpline::new(&x, &y)
//!     .with_sorting() // sort + merge duplicates (mean y, summed weights)
//!     .with_smooth(0.95)
//!     .fit()?;
//!
//! let slope = spline.differentiate_n(1).eval_point(2.0)?; // S'(2)
//! let curvature = spline.differentiate_n(2).eval_point(2.0)?; // S''(2)
//! let area = spline.integrate_1d(0.0, 4.0)?; // ∫ S(x) dx over [0, 4]
//! let cumulative = spline.antiderivative(); // F(x) with F(0) = 0
//!
//! assert!(slope > 0.0 && curvature.is_finite() && area > 0.0);
//! assert!((cumulative.eval_point(4.0)? - area).abs() < 1e-12);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```

#![deny(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(not(test), deny(clippy::panic))]

mod error;
mod grid;
mod linalg;
mod smoothing;
mod spline;
mod traits;

pub use crate::error::{CsapsError, Result, SplineError};
pub use crate::grid::{GridCubicSmoothingSpline, GridSpline};
pub use crate::smoothing::CubicSmoothingSpline;
pub use crate::spline::NdSpline;
pub use crate::traits::Real;

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, Array3, Axis, array, s};

    fn assert_close(a: f64, b: f64, tol: f64, ctx: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{ctx}: expected {b}, got {a} (diff = {}, tol = {tol})",
            (a - b).abs()
        );
    }

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn test_nd_spline_is_send_sync_static_and_returnable() -> Result<()> {
        assert_send_sync_static::<NdSpline<f64>>();
        assert_send_sync_static::<NdSpline<f32>>();

        fn make_local_spline() -> Result<NdSpline<f64>> {
            let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
            let y = vec![0.0, 1.0, 4.0, 9.0, 16.0];
            CubicSmoothingSpline::new(&x, &y).with_smooth(0.9).fit()
        }

        let sp = make_local_spline()?;
        let d1 = sp.differentiate();
        let d2 = d1.differentiate();
        let vals = d2.eval_1d(&[1.5, 2.5])?;
        assert_eq!(vals.len(), 2);
        Ok(())
    }

    #[test]
    fn test_fit_and_eval_1d_and_no_panic_constructors() -> Result<()> {
        let x = [0.0_f64, 1.0, 2.5, 4.0];
        let y = [1.0_f64, 2.0, 5.25, 17.0];

        let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
        let xi = [0.0, 0.5, 1.0, 2.0, 2.5, 4.0, 4.5];
        let yi_1d = spline.eval_1d(&xi)?;
        let yi_2d = spline.try_approximate(&xi)?;
        assert_eq!(yi_1d.len(), xi.len());
        for i in 0..xi.len() {
            assert_close(yi_1d[i], yi_2d[[0, i]], 1e-12, "eval_1d vs try_approximate");
        }

        // Unsorted evaluation queries on eval_1d must match pointwise results.
        let unsorted = [3.5, 0.2, 2.5, -0.5, 1.1];
        let yi_unsorted = spline.eval_1d(&unsorted)?;
        for (i, &xq) in unsorted.iter().enumerate() {
            let single = spline.eval_1d(&[xq])?[0];
            assert_close(yi_unsorted[i], single, 1e-12, "eval_1d unsorted");
        }

        // Builder eval_1d convenience method and fallible accessors.
        let built = CubicSmoothingSpline::new(&x, &y).with_smooth(0.8).build()?;
        assert_close(built.try_smooth()?, 0.8, 1e-12, "try_smooth");
        let via_builder = built.eval_1d(&xi)?;
        let via_spline = built.try_spline()?.eval_1d(&xi)?;
        for i in 0..xi.len() {
            assert_close(
                via_builder[i],
                via_spline[i],
                1e-12,
                "builder vs spline eval_1d",
            );
        }

        // Multi-dimensional spline must reject eval_1d with NotOneDimensional.
        let y2 = array![[0.0_f64, 1.0], [1.0, 2.0], [4.0, 5.0], [9.0, 10.0]];
        let sp2 = CubicSmoothingSpline::new(&x, &y2)
            .with_axis(Axis(0))
            .fit()?;
        assert!(matches!(
            sp2.eval_1d(&[1.0]),
            Err(SplineError::NotOneDimensional { ndim: 2 })
        ));

        // NdSpline::new returns Result errors instead of panicking.
        assert!(matches!(
            NdSpline::new(&[1.0_f64], Array2::zeros((1, 4))),
            Err(SplineError::TooFewPoints {
                actual: 1,
                minimum: 2
            })
        ));
        assert!(matches!(
            NdSpline::new(&[0.0_f64, 1.0], Array2::zeros((0, 4))),
            Err(SplineError::EmptyData { field: "coeffs" })
        ));

        // Empty N-D y array (0 rows) is rejected with EmptyData.
        let empty_y = Array2::<f64>::zeros((0, 4));
        assert!(matches!(
            CubicSmoothingSpline::new(&x, &empty_y).fit(),
            Err(SplineError::EmptyData { field: "y" })
        ));

        Ok(())
    }

    #[test]
    fn test_interpolation_smooth_one_and_natural_bc() -> Result<()> {
        let x = vec![0.0_f64, 0.7, 1.9, 3.1, 4.5, 6.0];
        let y = vec![1.0_f64, -0.5, 2.3, 0.2, -1.1, 3.4];

        let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;

        let yi = spline.eval_1d(&x)?;
        for (i, (&expected, &actual)) in y.iter().zip(yi.iter()).enumerate() {
            assert_close(actual, expected, 1e-11, &format!("node {i}"));
        }

        // Verify natural boundary conditions: S''(x_0) == 0 and S''(x_{N-1}) == 0.
        let d2 = spline.differentiate().differentiate();
        let endpoints = Array1::from_vec(vec![x[0], x[x.len() - 1]]);
        let d2_vals = d2.eval_1d(endpoints.view())?;
        assert_close(d2_vals[0], 0.0, 1e-11, "left natural BC");
        assert_close(d2_vals[1], 0.0, 1e-11, "right natural BC");
        Ok(())
    }

    #[test]
    fn test_c2_continuity_and_exact_cubic_reproduction() -> Result<()> {
        // Non-uniform knot spacing with non-uniform weights and intermediate smooth.
        let x = vec![0.0_f64, 0.4, 1.3, 2.8, 3.1, 5.0];
        let y = vec![1.2_f64, -0.4, 2.1, 0.7, -1.5, 2.8];
        let w = vec![1.0_f64, 2.5, 0.4, 3.0, 1.2, 0.8];

        let sp = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&w)
            .with_smooth(0.65)
            .fit()?;

        let d1 = sp.differentiate();
        let d2 = d1.differentiate();

        // Check C^0, C^1, C^2 continuity across every interior knot by evaluating
        // just to the left and right of x[k].
        let eps = 1e-9;
        for &xk in &x[1..x.len() - 1] {
            let lr = [xk - eps, xk + eps];
            let v0 = sp.eval_1d(&lr)?;
            let v1 = d1.eval_1d(&lr)?;
            let v2 = d2.eval_1d(&lr)?;

            assert_close(v0[0], v0[1], 1e-7, "C0 continuity");
            assert_close(v1[0], v1[1], 1e-6, "C1 continuity");
            assert_close(v2[0], v2[1], 1e-5, "C2 continuity");
        }

        // Exact reproduction of any straight line y = 3*x - 2 for any smooth in [0, 1].
        let y_lin: Vec<f64> = x.iter().map(|&xi| 3.0 * xi - 2.0).collect();
        let lin_fit = CubicSmoothingSpline::new(&x, &y_lin)
            .with_weights(&w)
            .with_smooth(0.42)
            .fit()?;
        let q = [0.2, 1.0, 2.5, 4.7];
        let yq = lin_fit.eval_1d(&q)?;
        for (&xq, &val) in q.iter().zip(yq.iter()) {
            assert_close(val, 3.0 * xq - 2.0, 1e-11, "linear exactness");
        }
        Ok(())
    }

    #[test]
    fn test_linear_regression_smooth_zero_unweighted_and_weighted() -> Result<()> {
        let x = vec![1.0_f64, 2.0, 3.5, 5.0, 7.0];
        let y = vec![2.1_f64, 3.9, 6.2, 10.5, 13.8];
        let w = vec![1.0_f64, 4.0, 0.5, 2.0, 3.0];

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
            .fit()?;
        let yi_w = fitted_w.eval_1d(&xi)?;
        for (i, &xq) in xi.iter().enumerate() {
            assert_close(yi_w[i], alpha + beta * xq, 1e-12, &format!("WLS at {i}"));
        }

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

        let fitted_u = CubicSmoothingSpline::new(&x, &y).with_smooth(0.0).fit()?;
        let yi_u = fitted_u.eval_1d(&xi)?;
        for (i, &xq) in xi.iter().enumerate() {
            assert_close(
                yi_u[i],
                u_alpha + u_beta * xq,
                1e-12,
                &format!("OLS at {i}"),
            );
        }
        Ok(())
    }

    #[test]
    fn test_smooth_zero_f32_large_n_well_conditioned() -> Result<()> {
        let n = 120usize;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
        let y: Vec<f32> = x.iter().map(|&xi| 2.5 * xi - 1.25).collect();

        let spline = CubicSmoothingSpline::new(&x, &y).with_smooth(0.0).fit()?;
        let xi = vec![0.0_f32, 5.5, 11.9];
        let yi = spline.eval_1d(&xi)?;
        for (&xq, &yq) in xi.iter().zip(yi.iter()) {
            let expected = 2.5 * xq - 1.25;
            assert!(
                (yq - expected).abs() < 1e-4,
                "f32 smooth=0 failed at {xq}: got {yq}, expected {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_small_point_counts_two_and_three() -> Result<()> {
        // N = 2: linear piece in cubic order-4 layout.
        let x2 = vec![1.0_f64, 3.0];
        let y2 = vec![2.0_f64, 6.0];
        let s2 = CubicSmoothingSpline::new(&x2, &y2)
            .with_smooth(0.4)
            .build()?;
        assert_eq!(s2.smooth(), Some(0.4));
        assert_eq!(s2.try_spline()?.order(), 4);
        let yi2 = s2.eval_1d(&[1.0, 2.0, 3.0])?;
        assert_close(yi2[0], 2.0, 1e-12, "N=2 left");
        assert_close(yi2[1], 4.0, 1e-12, "N=2 mid");
        assert_close(yi2[2], 6.0, 1e-12, "N=2 right");

        // Second derivative of N=2 spline must be 0 without panicking.
        let d2 = s2.try_spline()?.differentiate().differentiate();
        let d2_vals = d2.eval_1d(&[2.0])?;
        assert_close(d2_vals[0], 0.0, 1e-12, "N=2 second deriv");

        // N = 3: exercises the 1x1 pentadiagonal solver path.
        let x3 = vec![0.0_f64, 1.0, 2.0];
        let y3 = vec![0.0_f64, 1.0, 0.0];
        let s3 = CubicSmoothingSpline::new(&x3, &y3).with_smooth(1.0).fit()?;
        let yi3 = s3.eval_1d(&x3)?;
        assert_close(yi3[0], 0.0, 1e-12, "N=3 node 0");
        assert_close(yi3[1], 1.0, 1e-12, "N=3 node 1");
        assert_close(yi3[2], 0.0, 1e-12, "N=3 node 2");
        Ok(())
    }

    #[test]
    fn test_auto_smooth_getter_and_weights_effect() -> Result<()> {
        let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = vec![0.0_f64, 2.0, 0.5, 3.0, 4.0];

        let auto = CubicSmoothingSpline::new(&x, &y).build()?;
        let s = auto.try_smooth()?;
        assert!(s > 0.0 && s < 1.0, "auto smooth {s} out of (0, 1)");

        let unit_w = vec![1.0_f64; x.len()];
        let with_unit_w = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&unit_w)
            .fit()?;
        let xi = vec![0.5_f64, 1.5, 2.5, 3.5];
        let yi_auto = auto.eval_1d(&xi)?;
        let yi_unit = with_unit_w.eval_1d(&xi)?;
        for i in 0..xi.len() {
            assert_close(yi_unit[i], yi_auto[i], 1e-12, "unit weights equivalence");
        }

        let heavy_w = vec![1.0_f64, 1.0, 1000.0, 1.0, 1.0];
        let weighted = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&heavy_w)
            .with_smooth(0.5)
            .fit()?;
        let unweighted = CubicSmoothingSpline::new(&x, &y).with_smooth(0.5).fit()?;
        let at_2_w = weighted.eval_1d(&[2.0])?[0];
        let at_2_u = unweighted.eval_1d(&[2.0])?[0];
        assert!(
            (at_2_w - y[2]).abs() < (at_2_u - y[2]).abs(),
            "high weight did not pull spline closer to y[2]"
        );
        Ok(())
    }

    #[test]
    fn test_multidim_2d_and_3d_all_axes() -> Result<()> {
        let x = vec![0.0_f64, 1.0, 2.5, 4.0, 5.0];
        let xi = vec![0.5_f64, 2.0, 3.5];

        // 2-D with Axis(0) (samples along rows, shape (5, 3)).
        let y2_axis0 = Array2::from_shape_fn((5, 3), |(i, c)| (i as f64).sin() + 0.5 * (c as f64));
        let fit_2d_0 = CubicSmoothingSpline::new(&x, &y2_axis0)
            .with_axis(Axis(0))
            .with_smooth(0.7)
            .build()?;
        let res_2d_0 = fit_2d_0.approximate(&xi)?;
        assert_eq!(res_2d_0.shape(), &[3, 3]);

        for c in 0..3 {
            let col_1d = y2_axis0.column(c).to_owned();
            let expected = CubicSmoothingSpline::new(&x, &col_1d)
                .with_smooth(0.7)
                .fit()?
                .eval_1d(&xi)?;
            for r in 0..xi.len() {
                assert_close(res_2d_0[[r, c]], expected[r], 1e-11, "2D Axis(0)");
            }
        }

        // 3-D array with shape (2, 5, 3), testing Axis(1) (middle axis).
        let y3 = Array3::from_shape_fn((2, 5, 3), |(a, i, b)| {
            (a as f64 + 1.0) * x[i].powi(2) - (b as f64) * x[i]
        });
        let fit_3d_1 = CubicSmoothingSpline::new(&x, &y3)
            .with_axis(Axis(1))
            .with_smooth(0.85)
            .build()?;
        let res_3d_1 = fit_3d_1.approximate(&xi)?;
        assert_eq!(res_3d_1.shape(), &[2, 3, 3]);

        for a in 0..2 {
            for b in 0..3 {
                let fiber: Array1<f64> = y3.slice(s![a, .., b]).to_owned();
                let expected = CubicSmoothingSpline::new(&x, &fiber)
                    .with_smooth(0.85)
                    .fit()?
                    .eval_1d(&xi)?;
                for r in 0..xi.len() {
                    assert_close(res_3d_1[[a, r, b]], expected[r], 1e-11, "3D Axis(1)");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_differentiate_exact_cubic_and_finite_diff() -> Result<()> {
        let x: Vec<f64> = (0..=40).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|&v| v.sin()).collect();

        let sp = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
        let d1 = sp.differentiate();
        let d2 = d1.differentiate();
        let d3 = d2.differentiate();
        let d4 = d3.differentiate();

        let q = Array1::from_vec(vec![0.55, 1.23, 2.71]);
        let h = 1e-6;
        let q_plus = &q + h;
        let q_minus = &q - h;

        let fd1 = (sp.eval_1d(&q_plus)? - sp.eval_1d(&q_minus)?) / (2.0 * h);
        let d1_val = d1.eval_1d(&q)?;
        let d2_val = d2.eval_1d(&q)?;
        let d4_val = d4.eval_1d(&q)?;

        for i in 0..q.len() {
            assert_close(d1_val[i], fd1[i], 1e-7, "1st derivative vs FD");
            assert_close(d1_val[i], q[i].cos(), 1e-5, "sin' == cos");
            assert_close(d2_val[i], -q[i].sin(), 1e-3, "sin'' == -sin");
            assert_close(d4_val[i], 0.0, 1e-12, "4th derivative of cubic == 0");
        }
        Ok(())
    }

    #[test]
    fn test_evaluation_edge_cases() -> Result<()> {
        let x = vec![1.0_f64, 2.0, 3.0, 4.0];
        let y = vec![1.0_f64, 4.0, 9.0, 16.0];

        let fitted = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).build()?;
        let sp = fitted.try_spline()?;

        let empty: Vec<f64> = vec![];
        let empty_res = sp.approximate(&empty);
        assert_eq!(empty_res.shape(), &[1, 0]);

        let unsorted = vec![3.5, 0.0, 2.0, 5.0, 1.0, 4.0];
        let res_unsorted = fitted.approximate(&unsorted)?;
        for (i, &xq) in unsorted.iter().enumerate() {
            let single = fitted.approximate(&[xq])?[0];
            assert_close(res_unsorted[i], single, 1e-12, "unsorted xi consistency");
        }

        let special = vec![f64::NEG_INFINITY, f64::NAN, f64::INFINITY];
        let special_res = sp.approximate(&special);
        assert!(special_res[[0, 1]].is_nan());
        Ok(())
    }

    #[test]
    fn test_structured_validation_errors() -> Result<()> {
        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f64], &[2.0_f64]).build(),
            Err(SplineError::TooFewPoints {
                actual: 1,
                minimum: 2
            })
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0]).build(),
            Err(SplineError::NonMonotonicSites)
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f64, 3.0, 2.0], &[1.0, 2.0, 3.0]).build(),
            Err(SplineError::NonMonotonicSites)
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, f64::NAN, 2.0], &[1.0, 2.0, 3.0]).build(),
            Err(SplineError::NonFiniteInput { field: "x" })
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[f64::NEG_INFINITY, 0.0, 2.0], &[1.0, 2.0, 3.0]).build(),
            Err(SplineError::NonFiniteInput { field: "x" })
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, f64::NAN, 3.0]).build(),
            Err(SplineError::NonFiniteInput { field: "y" })
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_smooth(f64::NAN)
                .build(),
            Err(SplineError::InvalidSmooth { .. })
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_smooth(1.5)
                .build(),
            Err(SplineError::InvalidSmooth { .. })
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, 0.0, 1.0])
                .build(),
            Err(SplineError::InvalidWeight)
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, -1.0, 1.0])
                .build(),
            Err(SplineError::InvalidWeight)
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, f64::NAN, 1.0])
                .build(),
            Err(SplineError::InvalidWeight)
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, 1.0])
                .build(),
            Err(SplineError::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0])
                .with_axis(Axis(1))
                .build(),
            Err(SplineError::AxisOutOfBounds { axis: 1, ndim: 1 })
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0]).build(),
            Err(SplineError::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        assert!(matches!(
            CubicSmoothingSpline::new(&[0.0_f32, 1e-25, 1.0], &[1.0_f32, 2.0, 3.0]).build(),
            Err(SplineError::InvalidSiteSpacing)
        ));

        let unbuilt = CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0], &[1.0, 2.0, 3.0]);
        assert!(matches!(
            unbuilt.approximate(&[0.5]),
            Err(SplineError::NotBuilt)
        ));
        assert!(matches!(
            unbuilt.eval_1d(&[0.5]),
            Err(SplineError::NotBuilt)
        ));
        assert!(matches!(unbuilt.try_spline(), Err(SplineError::NotBuilt)));
        assert!(matches!(unbuilt.try_smooth(), Err(SplineError::NotBuilt)));
        assert!(matches!(
            unbuilt.clone().try_into_spline(),
            Err(SplineError::NotBuilt)
        ));

        let built = unbuilt.build()?;
        assert!(matches!(
            built.approximate(&[f64::NAN]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            built.approximate(&[f64::INFINITY]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            built.eval_1d(&[f64::NAN]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        let empty: [f64; 0] = [];
        assert!(matches!(
            built.approximate(&empty),
            Err(SplineError::EmptyEvaluationSites)
        ));
        assert!(matches!(
            built.eval_1d(&empty),
            Err(SplineError::EmptyEvaluationSites)
        ));

        let breaks_short = Array1::from_vec(vec![1.0_f64]);
        let coeffs_ok = Array2::zeros((1, 4));
        assert!(matches!(
            NdSpline::try_new(&breaks_short, coeffs_ok),
            Err(SplineError::TooFewPoints {
                actual: 1,
                minimum: 2
            })
        ));

        let breaks_ok = Array1::from_vec(vec![0.0_f64, 1.0, 2.0]);
        let coeffs_bad_cols = Array2::zeros((1, 5));
        assert!(matches!(
            NdSpline::try_new(&breaks_ok, coeffs_bad_cols),
            Err(SplineError::InvalidCoefficients { cols: 5, pieces: 2 })
        ));
        Ok(())
    }

    #[test]
    fn test_grid_2d_and_3d_tensor_product_equivalence() -> Result<()> {
        use ndarray::{Ix2, Ix3};

        assert_send_sync_static::<GridSpline<f64, Ix2>>();
        assert_send_sync_static::<GridSpline<f32, Ix3>>();

        // 2-D non-uniform grid with distinct per-axis smooth and per-axis weights.
        let x0 = array![0.0_f64, 0.6, 1.5, 2.3, 3.4, 4.5];
        let x1 = array![-1.0_f64, -0.2, 0.5, 1.4, 2.2];
        let w0 = array![1.0_f64, 2.0, 0.5, 1.5, 3.0, 1.0];
        let w1 = array![2.0_f64, 1.0, 1.5, 0.8, 2.5];

        let z = Array2::from_shape_fn((x0.len(), x1.len()), |(i, j)| {
            (0.8 * x0[i]).sin() * (0.6 * x1[j]).cos() + 0.2 * x0[i] * x1[j]
        });

        let xi0 = Array1::linspace(-0.2_f64, 4.7, 13);
        let xi1 = Array1::linspace(-1.2_f64, 2.4, 11);

        let built_grid = GridCubicSmoothingSpline::new([&x0, &x1], &z)
            .with_weights([&w0, &w1])
            .with_per_axis_smooth([Some(0.65), Some(0.85)])
            .build()?;

        assert_eq!(built_grid.try_smooth()?, &[0.65, 0.85]);
        let grid_sp = built_grid.try_spline()?;
        assert_eq!(grid_sp.ndim(), 2);
        assert_eq!(grid_sp.orders(), &[4, 4]);
        assert_eq!(grid_sp.pieces(), &[5, 4]);

        let zi_grid = grid_sp.eval_2d(&xi0, &xi1)?;
        let zi_builder = built_grid.approximate([&xi0, &xi1])?;

        // Manual sequential 1-D fits along Axis(0) then Axis(1).
        let step0 = CubicSmoothingSpline::new(&x0, &z)
            .with_axis(Axis(0))
            .with_weights(&w0)
            .with_smooth(0.65)
            .build()?
            .approximate(&xi0)?;
        let expected_2d = CubicSmoothingSpline::new(&x1, &step0)
            .with_axis(Axis(1))
            .with_weights(&w1)
            .with_smooth(0.85)
            .build()?
            .approximate(&xi1)?;

        for i in 0..xi0.len() {
            for j in 0..xi1.len() {
                assert_close(zi_grid[[i, j]], expected_2d[[i, j]], 1e-11, "2D grid vs 1D");
                assert_close(
                    zi_builder[[i, j]],
                    zi_grid[[i, j]],
                    1e-12,
                    "builder vs spline",
                );
                let pt = grid_sp.eval_point(xi0[i], xi1[j])?;
                assert_close(pt, zi_grid[[i, j]], 1e-12, "eval_point vs eval_2d");
            }
        }

        // 3-D volume (5 x 4 x 6) with auto-smooth + single-axis override.
        let vx = Array1::linspace(0.0_f64, 2.0, 5);
        let vy = Array1::linspace(-1.0_f64, 1.0, 4);
        let vz = Array1::linspace(1.0_f64, 4.0, 6);
        let vol = Array3::from_shape_fn((vx.len(), vy.len(), vz.len()), |(i, j, k)| {
            vx[i].powi(2) - 0.5 * vy[j] + (0.7 * vz[k]).sin()
        });

        let vol_built = GridCubicSmoothingSpline::new([&vx, &vy, &vz], &vol)
            .with_axis_smooth(Axis(1), 0.75)
            .build()?;
        let p_vec = vol_built.try_smooth()?;
        assert_eq!(p_vec.len(), 3);
        assert_close(p_vec[1], 0.75, 1e-12, "3D axis 1 smooth override");

        let qx = Array1::linspace(0.2_f64, 1.8, 4);
        let qy = Array1::linspace(-0.8_f64, 0.8, 3);
        let qz = Array1::linspace(1.5_f64, 3.5, 5);

        let vol_eval = vol_built.approximate([&qx, &qy, &qz])?;
        let s0 = CubicSmoothingSpline::new(&vx, &vol)
            .with_axis(Axis(0))
            .build()?
            .approximate(&qx)?;
        let s1 = CubicSmoothingSpline::new(&vy, &s0)
            .with_axis(Axis(1))
            .with_smooth(0.75)
            .build()?
            .approximate(&qy)?;
        let s2 = CubicSmoothingSpline::new(&vz, &s1)
            .with_axis(Axis(2))
            .build()?
            .approximate(&qz)?;

        for i in 0..qx.len() {
            for j in 0..qy.len() {
                for k in 0..qz.len() {
                    assert_close(
                        vol_eval[[i, j, k]],
                        s2[[i, j, k]],
                        1e-11,
                        "3D volume tensor product",
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn test_grid_interpolation_bilinear_and_partial_derivatives() -> Result<()> {
        let x = Array1::linspace(-2.0_f64, 2.0, 17);
        let y = Array1::linspace(-1.5_f64, 1.5, 15);

        // Smooth surface z = sin(x) * cos(y)
        let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| x[i].sin() * y[j].cos());
        let sp = GridCubicSmoothingSpline::new([&x, &y], &z)
            .with_smooth(1.0)
            .fit()?;

        // Exact interpolation at grid nodes.
        let at_nodes = sp.eval_2d(&x, &y)?;
        for i in 0..x.len() {
            for j in 0..y.len() {
                assert_close(at_nodes[[i, j]], z[[i, j]], 1e-11, "2D node interpolation");
            }
        }

        // Partial derivatives: dz/dx = cos(x)*cos(y), dz/dy = -sin(x)*sin(y),
        // and mixed partial commutativity d^2 z / (dx dy) == d^2 z / (dy dx).
        let dz_dx = sp.differentiate_axis(Axis(0))?;
        let dz_dy = sp.differentiate_axis(Axis(1))?;
        let d2_xy = dz_dx.differentiate_axis(Axis(1))?;
        let d2_yx = dz_dy.differentiate_axis(Axis(0))?;

        for &(qx, qy) in &[(-0.7_f64, 0.4_f64), (0.0, 0.0), (0.85, -0.6)] {
            assert_close(
                dz_dx.eval_point(qx, qy)?,
                qx.cos() * qy.cos(),
                2e-4,
                "dz/dx analytical",
            );
            assert_close(
                dz_dy.eval_point(qx, qy)?,
                -qx.sin() * qy.sin(),
                2e-4,
                "dz/dy analytical",
            );
            assert_close(
                d2_xy.eval_point(qx, qy)?,
                d2_yx.eval_point(qx, qy)?,
                1e-11,
                "Clairaut mixed partials",
            );
        }

        // Exact bilinear reproduction for smooth = 0.0: z = 2.5*x - 1.5*y + 0.8*x*y + 3.0
        let z_bilin = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
            2.5 * x[i] - 1.5 * y[j] + 0.8 * x[i] * y[j] + 3.0
        });
        let sp_bilin = GridCubicSmoothingSpline::new([&x, &y], &z_bilin)
            .with_smooth(0.0)
            .fit()?;
        for &(qx, qy) in &[(-1.8_f64, -1.2_f64), (0.3, 0.9), (1.7, -0.5)] {
            let expected = 2.5 * qx - 1.5 * qy + 0.8 * qx * qy + 3.0;
            assert_close(
                sp_bilin.eval_point(qx, qy)?,
                expected,
                1e-11,
                "bilinear smooth=0 exactness",
            );
        }

        Ok(())
    }

    #[test]
    fn test_grid_validation_errors() -> Result<()> {
        let x = array![0.0_f64, 1.0, 2.0];
        let y = array![0.0_f64, 1.0, 2.0, 3.0];
        let z = Array2::<f64>::zeros((3, 4));

        // Wrong number of coordinate vectors.
        assert!(matches!(
            GridCubicSmoothingSpline::new([&x], &z).fit(),
            Err(SplineError::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));

        // Axis length mismatch.
        assert!(matches!(
            GridCubicSmoothingSpline::new([&y, &y], &z).fit(),
            Err(SplineError::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ));

        // Out-of-bounds axis override & invalid weights.
        assert!(matches!(
            GridCubicSmoothingSpline::new([&x, &y], &z)
                .with_axis_smooth(Axis(2), 0.5)
                .fit(),
            Err(SplineError::AxisOutOfBounds { axis: 2, ndim: 2 })
        ));
        assert!(matches!(
            GridCubicSmoothingSpline::new([&x, &y], &z)
                .with_axis_weights(Axis(0), &[1.0, -2.0, 1.0])
                .fit(),
            Err(SplineError::InvalidWeight)
        ));

        // Unbuilt accessors return NotBuilt.
        let unbuilt = GridCubicSmoothingSpline::new([&x, &y], &z);
        assert!(matches!(unbuilt.try_spline(), Err(SplineError::NotBuilt)));
        assert!(matches!(unbuilt.try_smooth(), Err(SplineError::NotBuilt)));
        assert!(matches!(
            unbuilt.approximate([&x, &y]),
            Err(SplineError::NotBuilt)
        ));

        let sp = unbuilt.fit()?;
        assert!(matches!(
            sp.differentiate_axis(Axis(2)),
            Err(SplineError::AxisOutOfBounds { axis: 2, ndim: 2 })
        ));
        assert!(matches!(
            sp.eval_point(f64::NAN, 0.5),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        let empty: [f64; 0] = [];
        assert!(matches!(
            sp.eval_2d(&empty, &y),
            Err(SplineError::EmptyEvaluationSites)
        ));

        // GridSpline::new returns Result error without panicking.
        assert!(matches!(
            GridSpline::new([&x, &y], Array2::<f64>::zeros((5, 12))),
            Err(SplineError::InvalidCoefficients { cols: 5, pieces: 2 })
        ));

        Ok(())
    }

    #[test]
    fn test_with_sorting_sorts_and_merges_duplicates() -> Result<()> {
        // Unsorted sites with a duplicate at x = 2.0.
        let xs = [3.0_f64, 1.0, 2.0, 2.0, 0.0, 4.0];
        let ys = [3.2_f64, 0.8, 2.1, 1.9, 0.1, 3.9];

        // Without sorting the input is rejected.
        assert!(matches!(
            CubicSmoothingSpline::new(&xs, &ys).build(),
            Err(SplineError::NonMonotonicSites)
        ));

        // Reference: manually sorted data; the duplicates become their mean with summed weight.
        let x_ref = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y_ref = [0.1_f64, 0.8, 2.0, 3.2, 3.9];
        let w_ref = [1.0_f64, 1.0, 2.0, 1.0, 1.0];
        let q = [0.0_f64, 0.7, 1.5, 2.0, 2.6, 4.0];

        // Explicit smoothing parameters and the automatic (`None`) heuristic must all agree.
        for smooth in [Some(0.0), Some(0.4), Some(1.0), None] {
            let mut got = CubicSmoothingSpline::new(&xs, &ys).with_sorting();
            let mut want = CubicSmoothingSpline::new(&x_ref, &y_ref).with_weights(&w_ref);
            if let Some(p) = smooth {
                got = got.with_smooth(p);
                want = want.with_smooth(p);
            }
            let got = got.fit()?;
            let want = want.fit()?;

            assert_eq!(got.breaks().len(), 5, "unique sites for smooth={smooth:?}");
            let a = got.eval_1d(&q)?;
            let b = want.eval_1d(&q)?;
            for i in 0..q.len() {
                assert_close(a[i], b[i], 1e-12, "sorting equals manual merge");
            }
        }

        // Interpolation passes through the mean of the duplicates.
        let interp = CubicSmoothingSpline::new(&xs, &ys)
            .with_sorting()
            .with_smooth(1.0)
            .fit()?;
        assert_close(interp.eval_1d(&[2.0])?[0], 2.0, 1e-12, "mean of duplicates");
        Ok(())
    }

    #[test]
    fn test_with_sorting_weighted_duplicates_and_noop_on_clean_data() -> Result<()> {
        // Weighted duplicates at x = 2: y = (4*1 + 6*3) / 4 = 5.5 with merged weight 4.
        let x = [2.0_f64, 0.0, 2.0, 1.0, 3.0];
        let y = [4.0_f64, 0.0, 6.0, 1.0, 9.0];
        let w = [1.0_f64, 1.0, 3.0, 2.0, 1.0];

        let got = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&w)
            .with_sorting()
            .with_smooth(0.7)
            .fit()?;
        let want = CubicSmoothingSpline::new(&[0.0_f64, 1.0, 2.0, 3.0], &[0.0_f64, 1.0, 5.5, 9.0])
            .with_weights(&[1.0_f64, 2.0, 4.0, 1.0])
            .with_smooth(0.7)
            .fit()?;
        let q = [0.3_f64, 1.2, 2.0, 2.9];
        let (a, b) = (got.eval_1d(&q)?, want.eval_1d(&q)?);
        for i in 0..q.len() {
            assert_close(a[i], b[i], 1e-12, "weighted duplicate merge");
        }

        // On already sorted, duplicate-free data `with_sorting` is an exact no-op.
        let xc = [0.0_f64, 0.5, 1.5, 2.0, 3.5];
        let yc = [1.0_f64, 0.3, 2.2, 1.8, 0.4];
        let wc = [1.0_f64, 2.0, 0.5, 1.5, 1.0];
        let plain = CubicSmoothingSpline::new(&xc, &yc).with_smooth(0.6).fit()?;
        let sorted = CubicSmoothingSpline::new(&xc, &yc)
            .with_sorting()
            .with_smooth(0.6)
            .fit()?;
        assert_eq!(plain, sorted);
        let plain_w = CubicSmoothingSpline::new(&xc, &yc)
            .with_weights(&wc)
            .fit()?;
        let sorted_w = CubicSmoothingSpline::new(&xc, &yc)
            .with_weights(&wc)
            .with_sorting()
            .fit()?;
        assert_eq!(plain_w, sorted_w);
        Ok(())
    }

    #[test]
    fn test_with_sorting_multidim_and_axis() -> Result<()> {
        // Two channels stored as rows (samples along the last axis), unsorted with a duplicate.
        let x = [2.0_f64, 0.0, 3.0, 2.0, 1.0];
        let y = array![[4.0_f64, 0.0, 9.0, 4.4, 1.0], [1.0, 5.0, -2.0, 1.2, 3.0]];
        let sp = CubicSmoothingSpline::new(&x, &y)
            .with_sorting()
            .with_smooth(0.8)
            .fit()?;
        assert_eq!(sp.ndim(), 2);

        let x_ref = [0.0_f64, 1.0, 2.0, 3.0];
        let w_ref = [1.0_f64, 1.0, 2.0, 1.0];
        let rows = [[0.0_f64, 1.0, 4.2, 9.0], [5.0, 3.0, 1.1, -2.0]];
        let q = [0.4_f64, 1.6, 2.5];
        let got = sp.try_approximate(&q)?;
        for (r, row) in rows.iter().enumerate() {
            let want = CubicSmoothingSpline::new(&x_ref, row)
                .with_weights(&w_ref)
                .with_smooth(0.8)
                .fit()?
                .eval_1d(&q)?;
            for i in 0..q.len() {
                assert_close(got[[r, i]], want[i], 1e-12, "row-wise merge");
            }
        }

        // Samples along Axis(0): shape (5, 2) must give the same spline.
        let y_t = y.t().to_owned();
        let sp_t = CubicSmoothingSpline::new(&x, &y_t)
            .with_axis(Axis(0))
            .with_sorting()
            .with_smooth(0.8)
            .fit()?;
        let got_t = sp_t.try_approximate(&q)?;
        for r in 0..2 {
            for i in 0..q.len() {
                assert_close(got_t[[r, i]], got[[r, i]], 1e-12, "Axis(0) layout");
            }
        }

        // The builder keeps evaluating with the original N-D shape.
        let built = CubicSmoothingSpline::new(&x, &y_t)
            .with_axis(Axis(0))
            .with_sorting()
            .build()?;
        assert_eq!(built.approximate(&q)?.shape(), &[3, 2]);
        Ok(())
    }

    #[test]
    fn test_with_sorting_validation_errors() -> Result<()> {
        // NaN / Inf sites are still rejected (before sorting).
        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f64, f64::NAN, 0.0], &[1.0, 2.0, 3.0])
                .with_sorting()
                .build(),
            Err(SplineError::NonFiniteInput { field: "x" })
        ));
        // Fewer than two distinct sites remain.
        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f64, 1.0, 1.0], &[1.0, 2.0, 3.0])
                .with_sorting()
                .build(),
            Err(SplineError::TooFewPoints {
                actual: 1,
                minimum: 2
            })
        ));
        // Length mismatch and invalid weights are still detected.
        assert!(matches!(
            CubicSmoothingSpline::new(&[2.0_f64, 1.0, 0.0], &[1.0, 2.0])
                .with_sorting()
                .build(),
            Err(SplineError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            CubicSmoothingSpline::new(&[2.0_f64, 1.0, 0.0], &[1.0, 2.0, 3.0])
                .with_weights(&[1.0, -1.0, 1.0])
                .with_sorting()
                .build(),
            Err(SplineError::InvalidWeight)
        ));
        // Spacing is validated after sorting (here 1e-25 overflows `1/dx^2` in f32).
        assert!(matches!(
            CubicSmoothingSpline::new(&[1.0_f32, 0.0, 1e-25], &[1.0_f32, 2.0, 3.0])
                .with_sorting()
                .build(),
            Err(SplineError::InvalidSiteSpacing)
        ));
        Ok(())
    }

    #[test]
    fn test_differentiate_n_matches_repeated_differentiate() -> Result<()> {
        let x: Vec<f64> = (0..=20).map(|i| i as f64 * 0.25).collect();
        let y: Vec<f64> = x.iter().map(|&v| (0.8 * v).sin()).collect();
        let sp = CubicSmoothingSpline::new(&x, &y).with_smooth(0.9).fit()?;

        assert_eq!(sp.differentiate_n(0), sp);
        assert_eq!(sp.differentiate_n(1), sp.differentiate());
        assert_eq!(sp.differentiate_n(2), sp.differentiate().differentiate());

        // Third derivative of a cubic is piecewise constant (order 1) but not zero.
        let d3 = sp.differentiate_n(3);
        assert_eq!(d3.order(), 1);
        assert!(d3.coeffs().iter().any(|&c| c != 0.0));

        // From the 4th derivative on, a cubic spline is identically zero (also for huge `n`).
        for n in [4, 5, 100, usize::MAX] {
            let dn = sp.differentiate_n(n);
            assert_eq!(dn.order(), 1, "order for n={n}");
            assert!(dn.coeffs().iter().all(|&c| c == 0.0), "zero for n={n}");
        }

        // Exact check on a known cubic p(t) = 1 + 2t + 3t^2 + 4t^3 on [0, 1].
        let cubic = NdSpline::try_new(&array![0.0_f64, 1.0], array![[4.0_f64, 3.0, 2.0, 1.0]])?;
        assert_close(
            cubic.differentiate_n(1).eval_1d(&[0.5])?[0],
            12.0 * 0.25 + 3.0 + 2.0,
            1e-12,
            "p'",
        );
        assert_close(
            cubic.differentiate_n(2).eval_1d(&[0.5])?[0],
            24.0 * 0.5 + 6.0,
            1e-12,
            "p''",
        );
        assert_close(
            cubic.differentiate_n(3).eval_1d(&[0.5])?[0],
            24.0,
            1e-12,
            "p'''",
        );
        assert_close(
            cubic.differentiate_n(4).eval_1d(&[0.5])?[0],
            0.0,
            1e-12,
            "p''''",
        );

        // Multi-dimensional splines are differentiated per row.
        let y2 = array![[0.0_f64, 1.0, 4.0, 9.0, 16.0], [1.0, 0.0, 1.0, 0.0, 1.0]];
        let x5 = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let sp2 = CubicSmoothingSpline::new(&x5, &y2).with_smooth(0.9).fit()?;
        assert_eq!(sp2.differentiate_n(2), sp2.differentiate().differentiate());
        Ok(())
    }

    #[test]
    fn test_antiderivative_and_integrate_known_polynomials() -> Result<()> {
        // S(x) = x on [0, 1], S(x) = 1 + 2 (x - 1) on [1, 3] (continuous, order 4 layout).
        let breaks = array![0.0_f64, 1.0, 3.0];
        let coeffs = array![[0.0_f64, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0]];
        let sp = NdSpline::try_new(&breaks, coeffs)?;

        let big_f = sp.antiderivative();
        assert_eq!(big_f.order(), sp.order() + 1);
        assert_eq!(big_f.pieces(), sp.pieces());
        assert_close(big_f.eval_1d(&[0.0])?[0], 0.0, 1e-14, "F(x0) == 0");
        assert_close(big_f.eval_1d(&[1.0])?[0], 0.5, 1e-14, "F(1)");
        assert_close(big_f.eval_1d(&[3.0])?[0], 6.5, 1e-14, "F(3)");

        assert_close(sp.integrate_1d(0.0, 3.0)?, 6.5, 1e-13, "full integral");
        assert_close(sp.integrate_1d(3.0, 0.0)?, -6.5, 1e-13, "reversed bounds");
        assert_close(sp.integrate_1d(0.5, 2.0)?, 2.375, 1e-13, "spans a knot");
        assert_close(sp.integrate_1d(1.7, 1.7)?, 0.0, 1e-14, "empty interval");
        // Extrapolation uses the boundary pieces: S(x) = x left of 0, 1 + 2 (x - 1) right of 3.
        assert_close(
            sp.integrate_1d(-1.0, 0.0)?,
            -0.5,
            1e-13,
            "left extrapolation",
        );
        assert_close(
            sp.integrate_1d(3.0, 4.0)?,
            6.0,
            1e-13,
            "right extrapolation",
        );

        // Additivity: ∫_a^c = ∫_a^b + ∫_b^c for any split point.
        let (a, b, c) = (-0.4_f64, 1.9, 3.6);
        assert_close(
            sp.integrate_1d(a, c)?,
            sp.integrate_1d(a, b)? + sp.integrate_1d(b, c)?,
            1e-12,
            "additivity",
        );

        // Fundamental theorem: F' == S and F is C^0 across the interior knot.
        let q = [0.1_f64, 0.9, 1.0, 1.4, 2.8];
        let s_vals = sp.eval_1d(&q)?;
        let df_vals = big_f.differentiate().eval_1d(&q)?;
        for i in 0..q.len() {
            assert_close(df_vals[i], s_vals[i], 1e-12, "F' == S");
        }
        let eps = 1e-9;
        let around = big_f.eval_1d(&[1.0 - eps, 1.0 + eps])?;
        assert_close(around[0], around[1], 1e-8, "F continuous at knot");
        Ok(())
    }

    #[test]
    fn test_integrate_fitted_splines_multidim_and_errors() -> Result<()> {
        // ∫_0^π sin(x) dx = 2; natural boundary conditions match sin'' = 0 at both ends.
        let x: Vec<f64> = (0..=30)
            .map(|i| i as f64 * std::f64::consts::PI / 30.0)
            .collect();
        let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
        let sin_sp = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).fit()?;
        assert_close(
            sin_sp.integrate_1d(0.0, std::f64::consts::PI)?,
            2.0,
            1e-5,
            "integral of sin over [0, pi]",
        );
        assert_close(
            sin_sp.integrate_1d(0.0, std::f64::consts::FRAC_PI_2)?,
            1.0,
            1e-5,
            "integral of sin over [0, pi/2]",
        );

        // F' == S on a fitted multi-piece spline.
        let q = Array1::linspace(0.05_f64, 3.1, 17);
        let direct = sin_sp.eval_1d(&q)?;
        let via_f = sin_sp.antiderivative().differentiate().eval_1d(&q)?;
        for i in 0..q.len() {
            assert_close(via_f[i], direct[i], 1e-11, "F' == S (fitted)");
        }

        // Multi-dimensional: rows 2x + 1 and -x + 3 are reproduced exactly by natural splines.
        let xs = [0.0_f64, 1.0, 2.5, 4.0];
        let rows = array![[1.0_f64, 3.0, 6.0, 9.0], [3.0, 2.0, 0.5, -1.0]];
        let sp2 = CubicSmoothingSpline::new(&xs, &rows)
            .with_smooth(1.0)
            .fit()?;
        let areas = sp2.integrate(0.0, 4.0)?;
        assert_eq!(areas.len(), 2);
        assert_close(areas[0], 20.0, 1e-12, "integral of 2x + 1");
        assert_close(areas[1], 4.0, 1e-12, "integral of -x + 3");
        assert!(matches!(
            sp2.integrate_1d(0.0, 4.0),
            Err(SplineError::NotOneDimensional { ndim: 2 })
        ));

        // Bounds must be finite.
        assert!(matches!(
            sin_sp.integrate(f64::NAN, 1.0),
            Err(SplineError::NonFiniteInput { field: "a" })
        ));
        assert!(matches!(
            sin_sp.integrate_1d(0.0, f64::INFINITY),
            Err(SplineError::NonFiniteInput { field: "b" })
        ));

        // The generic implementation also works for f32.
        let x32 = [0.0_f32, 1.0, 2.0, 4.0];
        let y32 = [0.0_f32, 2.0, 4.0, 8.0];
        let sp32 = CubicSmoothingSpline::new(&x32, &y32)
            .with_smooth(1.0)
            .fit()?;
        assert!((sp32.integrate_1d(0.0, 4.0)? - 16.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn test_nan_semantics_lenient_vs_strict() -> Result<()> {
        let x = [0.0_f64, 1.0, 2.0, 3.0];
        let y = [0.0_f64, 1.0, 4.0, 9.0];
        let built = CubicSmoothingSpline::new(&x, &y).with_smooth(1.0).build()?;
        let sp = built.try_spline()?;

        // Lenient `NdSpline::approximate`: never fails, `NaN` propagates per column.
        let lenient = sp.approximate(&[0.5, f64::NAN, 2.5]);
        assert!(lenient[[0, 0]].is_finite());
        assert!(lenient[[0, 1]].is_nan());
        assert!(lenient[[0, 2]].is_finite());
        assert!(!sp.approximate(&[f64::INFINITY])[[0, 0]].is_finite());
        let empty: [f64; 0] = [];
        assert_eq!(sp.approximate(&empty).shape(), &[1, 0]);

        // Strict evaluators reject exactly those inputs.
        let nan_q = [0.5_f64, f64::NAN];
        assert!(matches!(
            sp.try_approximate(&nan_q),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            sp.eval_1d(&nan_q),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            built.approximate(&nan_q),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            built.approximate(&[f64::NEG_INFINITY]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            sp.try_approximate(&empty),
            Err(SplineError::EmptyEvaluationSites)
        ));

        // Strict and lenient agree on valid input.
        let q = [0.25_f64, 1.5, 2.75];
        let strict = sp.try_approximate(&q)?;
        let loose = sp.approximate(&q);
        for i in 0..q.len() {
            assert_close(strict[[0, i]], loose[[0, i]], 1e-15, "strict == lenient");
        }
        Ok(())
    }

    #[test]
    fn test_nd_spline_eval_point_and_into() -> Result<()> {
        // 1-D spline: exact agreement with eval_1d across interior, knots, and extrapolation.
        let x = [0.0_f64, 1.0, 2.5, 4.0];
        let y = [0.0_f64, 1.2, 5.1, 14.0];
        let builder = CubicSmoothingSpline::new(&x, &y).with_smooth(0.9);
        assert!(matches!(
            builder.eval_point(1.0),
            Err(SplineError::NotBuilt)
        ));

        let built = builder.build()?;
        let sp = built.try_spline()?;
        let queries = [-0.5_f64, 0.0, 0.5, 1.0, 2.0, 2.5, 3.7, 4.0, 5.0];
        let batch = sp.eval_1d(&queries)?;
        for (i, &q) in queries.iter().enumerate() {
            assert_close(sp.eval_point(q)?, batch[i], 1e-15, "eval_point == eval_1d");
            assert_close(
                built.eval_point(q)?,
                batch[i],
                1e-15,
                "builder eval_point == eval_1d",
            );
        }
        assert!(matches!(
            sp.eval_point(f64::NAN),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            sp.eval_point(f64::INFINITY),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));

        // Multi-dimensional spline: eval_point_into matches try_approximate and rejects bad length.
        let rows = array![[0.0_f64, 1.0, 2.5, 4.0], [1.0, 3.0, 6.0, 9.0]];
        let sp2 = CubicSmoothingSpline::new(&x, &rows)
            .with_smooth(1.0)
            .fit()?;
        assert!(matches!(
            sp2.eval_point(1.5),
            Err(SplineError::NotOneDimensional { ndim: 2 })
        ));

        let mut buf = [0.0_f64; 2];
        for &q in &queries {
            sp2.eval_point_into(q, &mut buf)?;
            let expected = sp2.try_approximate(&[q])?;
            assert_close(buf[0], expected[[0, 0]], 1e-15, "eval_point_into[0]");
            assert_close(buf[1], expected[[1, 0]], 1e-15, "eval_point_into[1]");
        }
        let mut short_buf = [0.0_f64; 1];
        assert!(matches!(
            sp2.eval_point_into(1.0, &mut short_buf),
            Err(SplineError::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            sp2.eval_point_into(f64::NAN, &mut buf),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        Ok(())
    }

    #[test]
    fn test_direct_integrate_avoids_large_offset_cancellation() -> Result<()> {
        // Piece 0 has huge area (~9.99e14); piece 1 is constant 1.0 on [999, 1000].
        // Evaluating F(b) - F(a) from breaks[0] would lose all digits of delta = 2^-20 to
        // catastrophic cancellation, whereas direct piece integration stays exact.
        let breaks = array![0.0_f64, 999.0, 1000.0];
        let coeffs = array![[1e12_f64, 1.0]];
        let sp = NdSpline::try_new(&breaks, coeffs)?;

        let a = 999.0_f64;
        let delta = 2.0_f64.powi(-20);
        let b = a + delta;
        let area = sp.integrate_1d(a, b)?;
        assert_close(area, delta, 1e-20, "direct sub-interval integration");
        assert_close(
            sp.integrate_1d(b, a)?,
            -delta,
            1e-20,
            "reversed sub-interval integration",
        );
        Ok(())
    }

    #[test]
    fn test_grid_eval_point_nd_and_calculus() -> Result<()> {
        // 2-D polynomial z(x, y) = 2*x + 3*y + x*y (exact under bilinear / natural cubic smooth=1).
        let x = Array1::linspace(0.0_f64, 2.0, 5);
        let y = Array1::linspace(0.0_f64, 3.0, 6);
        let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
            2.0 * x[i] + 3.0 * y[j] + x[i] * y[j]
        });
        let surf = GridCubicSmoothingSpline::new([&x, &y], &z)
            .with_smooth(1.0)
            .fit()?;

        // eval_point_nd agrees with eval_point.
        for &(px, py) in &[(-0.2, 0.5), (0.0, 0.0), (0.7, 1.9), (2.0, 3.0), (2.3, 3.5)] {
            assert_close(
                surf.eval_point_nd(&[px, py])?,
                surf.eval_point(px, py)?,
                1e-14,
                "2-D eval_point_nd == eval_point",
            );
        }

        // differentiate_axis_n matches repeated differentiate_axis and handles n = 0 / n >= order.
        assert_eq!(surf.differentiate_axis_n(Axis(0), 0)?, surf);
        assert_eq!(
            surf.differentiate_axis_n(Axis(0), 2)?,
            surf.differentiate_axis(Axis(0))?
                .differentiate_axis(Axis(0))?
        );
        let mixed_xy = surf
            .differentiate_axis_n(Axis(0), 1)?
            .differentiate_axis_n(Axis(1), 1)?;
        assert_close(
            mixed_xy.eval_point(1.1, 1.7)?,
            1.0,
            1e-11,
            "mixed partial ∂²z/∂x∂y == 1",
        );
        let zero_d4 = surf.differentiate_axis_n(Axis(0), 4)?;
        assert_eq!(zero_d4.orders(), &[1, 4]);
        assert_close(zero_d4.eval_point(1.0, 1.5)?, 0.0, 1e-15, "4th deriv == 0");

        // antiderivative_axis: ∫_0^x (2t + 3y + ty) dt = x^2 + 3xy + 0.5 x^2 y.
        let fx = surf.antiderivative_axis(Axis(0))?;
        assert_eq!(fx.orders(), &[5, 4]);
        assert_close(fx.eval_point(0.0, 2.1)?, 0.0, 1e-13, "Fx(0, y) == 0");
        let expected_fx = 1.5_f64.powi(2) + 3.0 * 1.5 * 2.2 + 0.5 * 1.5_f64.powi(2) * 2.2;
        assert_close(fx.eval_point(1.5, 2.2)?, expected_fx, 1e-11, "Fx(1.5, 2.2)");
        // Fundamental theorem: ∂/∂x (antiderivative_axis(0)) == original.
        let recovered = fx.differentiate_axis(Axis(0))?;
        assert_close(
            recovered.eval_point(1.3, 2.4)?,
            surf.eval_point(1.3, 2.4)?,
            1e-11,
            "d/dx Fx == S",
        );

        // 2-D box integral: ∫_0^2 ∫_0^3 (2x + 3y + xy) dy dx = 12 + 27 + 9 = 48.
        assert_close(
            surf.integrate_2d((0.0, 2.0), (0.0, 3.0))?,
            48.0,
            1e-11,
            "2-D full box",
        );
        assert_close(
            surf.integrate_2d((2.0, 0.0), (0.0, 3.0))?,
            -48.0,
            1e-11,
            "2-D reversed x bounds",
        );
        assert_close(
            surf.integrate_2d((2.0, 0.0), (3.0, 0.0))?,
            48.0,
            1e-11,
            "2-D doubly reversed bounds",
        );
        // Additivity across an interior split.
        let total = surf.integrate_2d((0.2, 1.8), (0.4, 2.7))?;
        let left = surf.integrate_2d((0.2, 1.1), (0.4, 2.7))?;
        let right = surf.integrate_2d((1.1, 1.8), (0.4, 2.7))?;
        assert_close(total, left + right, 1e-11, "2-D integral additivity");

        // 3-D volume spline: v(x, y, z) = 1 + x + 2*y + 3*z on [0, 1] x [0, 2] x [0, 3].
        let gx = Array1::linspace(0.0_f64, 1.0, 4);
        let gy = Array1::linspace(0.0_f64, 2.0, 5);
        let gz = Array1::linspace(0.0_f64, 3.0, 4);
        let v = Array3::from_shape_fn((gx.len(), gy.len(), gz.len()), |(i, j, k)| {
            1.0 + gx[i] + 2.0 * gy[j] + 3.0 * gz[k]
        });
        let vol = GridCubicSmoothingSpline::new([&gx, &gy, &gz], &v)
            .with_smooth(1.0)
            .fit()?;

        assert_close(
            vol.eval_point_nd(&[0.4, 1.3, 2.2])?,
            1.0 + 0.4 + 2.6 + 6.6,
            1e-11,
            "3-D eval_point_nd",
        );
        // ∫_0^1 ∫_0^2 ∫_0^3 (1 + x + 2y + 3z) dz dy dx = 6 * (1 + 0.5 + 2 + 4.5) = 48.
        assert_close(
            vol.integrate(&[(0.0, 1.0), (0.0, 2.0), (0.0, 3.0)])?,
            48.0,
            1e-11,
            "3-D box integral",
        );
        // Antiderivative along Axis(2) evaluated at (0.4, 1.3, 2.0):
        // ∫_0^2 (1 + 0.4 + 2.6 + 3z) dz = 4.0*2 + 1.5*4 = 14.0.
        let fz = vol.antiderivative_axis(Axis(2))?;
        assert_close(fz.eval_point_nd(&[0.4, 1.3, 2.0])?, 14.0, 1e-11, "3-D Fz");

        // Validation error checks.
        assert!(matches!(
            surf.differentiate_axis_n(Axis(2), 1),
            Err(SplineError::AxisOutOfBounds { axis: 2, ndim: 2 })
        ));
        assert!(matches!(
            surf.antiderivative_axis(Axis(2)),
            Err(SplineError::AxisOutOfBounds { axis: 2, ndim: 2 })
        ));
        assert!(matches!(
            surf.eval_point_nd(&[1.0]),
            Err(SplineError::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            surf.eval_point_nd(&[1.0, f64::NAN]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            surf.integrate(&[(0.0, 1.0)]),
            Err(SplineError::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            surf.integrate(&[(f64::NAN, 1.0), (0.0, 1.0)]),
            Err(SplineError::NonFiniteInput { field: "a" })
        ));
        assert!(matches!(
            surf.integrate(&[(0.0, 1.0), (0.0, f64::INFINITY)]),
            Err(SplineError::NonFiniteInput { field: "b" })
        ));
        Ok(())
    }

    #[test]
    fn test_sub_epsilon_spacing_reports_invalid_site_spacing() {
        // Two sites strictly ordered in IEEE-754 but separated by <= eps * scale.
        let x_near = [1.0_f64, 1.0 + f64::EPSILON, 2.0];
        let y = [0.0_f64, 1.0, 2.0];
        assert!(matches!(
            CubicSmoothingSpline::new(&x_near, &y).build(),
            Err(SplineError::InvalidSiteSpacing)
        ));
        // Even with sorting enabled, near-duplicates that aren't exact duplicates report
        // InvalidSiteSpacing rather than NonMonotonicSites.
        let x_unsorted = [2.0_f64, 1.0 + f64::EPSILON, 1.0];
        assert!(matches!(
            CubicSmoothingSpline::new(&x_unsorted, &y)
                .with_sorting()
                .build(),
            Err(SplineError::InvalidSiteSpacing)
        ));
    }
}
