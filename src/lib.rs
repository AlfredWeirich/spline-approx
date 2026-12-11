//! Natural cubic smoothing splines in piecewise-polynomial (`PP`) form on top of `ndarray`.
//!
//! This crate provides:
//! - [`CubicSmoothingSpline`]: a builder for fitting weighted or unweighted 1-D and N-D natural
//!   cubic smoothing splines along any array axis,
//! - [`NdSpline`]: a lifetime-free, owned (`Send + Sync + 'static`) piecewise-polynomial spline
//!   supporting fast evaluation and differentiation,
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
//! ## Quickstart
//!
//! ### 1-D Smoothing and Evaluation
//! ```
//! use spline_approx::CubicSmoothingSpline;
//!
//! let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
//! let y = vec![0.0_f64, 0.9, 1.8, 3.1, 3.9];
//!
//! let fitted = CubicSmoothingSpline::new(&x, &y)
//!     .with_smooth(0.85)
//!     .build()?;
//!
//! let xi = vec![0.5, 1.5, 2.5, 3.5];
//! let yi = fitted.approximate(&xi)?;
//! assert_eq!(yi.len(), 4);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```
//!
//! ### Multi-Dimensional Fitting Along Any Axis & Owned `NdSpline`
//! ```
//! use ndarray::{array, Array2, Axis};
//! use spline_approx::{CubicSmoothingSpline, NdSpline};
//!
//! fn fit_and_return() -> spline_approx::Result<NdSpline<f64>> {
//!     let x = array![0.0, 1.0, 2.0, 3.0];
//!     // 2 curves stored column-wise: samples along Axis(0)
//!     let y = Array2::from_shape_vec((4, 2), vec![
//!         0.0, 1.0,
//!         1.0, 2.0,
//!         4.0, 5.0,
//!         9.0, 10.0,
//!     ]).unwrap();
//!
//!     let built = CubicSmoothingSpline::new(&x, &y)
//!         .with_axis(Axis(0))
//!         .with_smooth(1.0)
//!         .build()?;
//!     Ok(built.into_spline().unwrap())
//! }
//!
//! let spline = fit_and_return()?;
//! let deriv = spline.differentiate();
//! let dy = deriv.approximate(&[1.5]);
//! assert_eq!(dy.shape(), &[2, 1]);
//! # Ok::<(), spline_approx::SplineError>(())
//! ```

mod error;
mod linalg;
mod smoothing;
mod spline;
mod traits;

pub use crate::error::{CsapsError, Result, SplineError};
pub use crate::smoothing::CubicSmoothingSpline;
pub use crate::spline::NdSpline;
pub use crate::traits::Real;

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, Array3, Axis, s};

    fn assert_close(a: f64, b: f64, tol: f64, ctx: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{ctx}: expected {b}, got {a} (diff = {}, tol = {tol})",
            (a - b).abs()
        );
    }

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn test_nd_spline_is_send_sync_static_and_returnable() {
        assert_send_sync_static::<NdSpline<f64>>();
        assert_send_sync_static::<NdSpline<f32>>();

        fn make_local_spline() -> NdSpline<f64> {
            let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
            let y = vec![0.0, 1.0, 4.0, 9.0, 16.0];
            CubicSmoothingSpline::new(&x, &y)
                .with_smooth(0.9)
                .build()
                .unwrap()
                .into_spline()
                .unwrap()
        }

        let sp = make_local_spline();
        let d1 = sp.differentiate();
        let d2 = d1.differentiate();
        let vals = d2.approximate(&[1.5, 2.5]);
        assert_eq!(vals.shape(), &[1, 2]);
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

        // Verify natural boundary conditions: S''(x_0) == 0 and S''(x_{N-1}) == 0.
        let d2 = fitted.spline().unwrap().differentiate().differentiate();
        let endpoints = Array1::from_vec(vec![x[0], x[x.len() - 1]]);
        let d2_vals = d2.approximate(endpoints.view());
        assert_close(d2_vals[[0, 0]], 0.0, 1e-11, "left natural BC");
        assert_close(d2_vals[[0, 1]], 0.0, 1e-11, "right natural BC");
    }

    #[test]
    fn test_c2_continuity_and_exact_cubic_reproduction() {
        // Non-uniform knot spacing with non-uniform weights and intermediate smooth.
        let x = vec![0.0_f64, 0.4, 1.3, 2.8, 3.1, 5.0];
        let y = vec![1.2_f64, -0.4, 2.1, 0.7, -1.5, 2.8];
        let w = vec![1.0_f64, 2.5, 0.4, 3.0, 1.2, 0.8];

        let fitted = CubicSmoothingSpline::new(&x, &y)
            .with_weights(&w)
            .with_smooth(0.65)
            .build()
            .unwrap();

        let sp = fitted.spline().unwrap();
        let d1 = sp.differentiate();
        let d2 = d1.differentiate();

        // Check C^0, C^1, C^2 continuity across every interior knot by evaluating
        // just to the left and right of x[k].
        let eps = 1e-9;
        for &xk in &x[1..x.len() - 1] {
            let lr = [xk - eps, xk + eps];
            let v0 = sp.approximate(&lr);
            let v1 = d1.approximate(&lr);
            let v2 = d2.approximate(&lr);

            assert_close(v0[[0, 0]], v0[[0, 1]], 1e-7, "C0 continuity");
            assert_close(v1[[0, 0]], v1[[0, 1]], 1e-6, "C1 continuity");
            assert_close(v2[[0, 0]], v2[[0, 1]], 1e-5, "C2 continuity");
        }

        // Exact reproduction of any quadratic/linear polynomial with S'' == 0 at endpoints,
        // e.g. a straight line y = 3*x - 2 for any smooth in [0, 1].
        let y_lin: Vec<f64> = x.iter().map(|&xi| 3.0 * xi - 2.0).collect();
        let lin_fit = CubicSmoothingSpline::new(&x, &y_lin)
            .with_weights(&w)
            .with_smooth(0.42)
            .build()
            .unwrap();
        let q = [0.2, 1.0, 2.5, 4.7];
        let yq = lin_fit.approximate(&q).unwrap();
        for (&xq, &val) in q.iter().zip(yq.iter()) {
            assert_close(val, 3.0 * xq - 2.0, 1e-11, "linear exactness");
        }
    }

    #[test]
    fn test_linear_regression_smooth_zero_unweighted_and_weighted() {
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
            .build()
            .unwrap();
        let yi_w = fitted_w.approximate(&xi).unwrap();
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
        // N = 2: linear piece in cubic order-4 layout.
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

        // Second derivative of N=2 spline must be 0 without panicking.
        let d2 = s2.spline().unwrap().differentiate().differentiate();
        let d2_vals = d2.approximate(&[2.0]);
        assert_close(d2_vals[[0, 0]], 0.0, 1e-12, "N=2 second deriv");

        // N = 3: exercises the 1x1 pentadiagonal solver path.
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

        // 2-D with Axis(0) (samples along rows, shape (5, 3)).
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

        // 3-D array with shape (2, 5, 3), testing Axis(1) (middle axis).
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
        let d4 = d3.differentiate();

        let q = Array1::from_vec(vec![0.55, 1.23, 2.71]);
        let h = 1e-6;
        let q_plus = &q + h;
        let q_minus = &q - h;

        let fd1 = (sp.approximate(&q_plus) - sp.approximate(&q_minus)) / (2.0 * h);
        let d1_val = d1.approximate(&q);
        let d2_val = d2.approximate(&q);
        let d4_val = d4.approximate(&q);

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

        let empty: Vec<f64> = vec![];
        let empty_res = sp.approximate(&empty);
        assert_eq!(empty_res.shape(), &[1, 0]);

        let unsorted = vec![3.5, 0.0, 2.0, 5.0, 1.0, 4.0];
        let res_unsorted = fitted.approximate(&unsorted).unwrap();
        for (i, &xq) in unsorted.iter().enumerate() {
            let single = fitted.approximate(&[xq]).unwrap()[0];
            assert_close(res_unsorted[i], single, 1e-12, "unsorted xi consistency");
        }

        let special = vec![f64::NEG_INFINITY, f64::NAN, f64::INFINITY];
        let special_res = sp.approximate(&special);
        assert!(special_res[[0, 1]].is_nan());
    }

    #[test]
    fn test_structured_validation_errors() {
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

        let built = unbuilt.build().unwrap();
        assert!(matches!(
            built.approximate(&[f64::NAN]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        assert!(matches!(
            built.approximate(&[f64::INFINITY]),
            Err(SplineError::NonFiniteInput { field: "xi" })
        ));
        let empty: [f64; 0] = [];
        assert!(matches!(
            built.approximate(&empty),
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
    }
}
