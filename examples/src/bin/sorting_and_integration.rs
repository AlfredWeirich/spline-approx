//! Sorting, calculus and integration showcase: from a messy sensor log to velocity, acceleration,
//! jerk and travelled distance.
//!
//! A vehicle's velocity is logged with a noisy sensor. The log is **not sorted by time** (it was
//! collected from several buffers) and some timestamps were **logged more than once**. Such data
//! is rejected by default (`NonMonotonicSites`); `CubicSmoothingSpline::with_sorting()` sorts the
//! samples and merges the duplicates into weight-averaged samples.
//!
//! From the fitted velocity spline `S(t)` the example then derives, all exactly in PP form:
//! - the acceleration `S'(t)` and jerk `S''(t)` via `NdSpline::differentiate_n`,
//! - the travelled distance `F(t) = ∫ S` via `NdSpline::antiderivative`,
//! - definite integrals (distance per time interval) via `NdSpline::integrate_1d`.
//!
//! Everything is compared against the analytical solution. Four tiles are shown:
//! 1. the raw log (re-logged timestamps highlighted) with the fitted velocity,
//! 2. acceleration and jerk against their analytical references,
//! 3. the distance `F(t)` against the analytical distance,
//! 4. the distance error `F(t) − s(t)`.
//!
//! A table of per-interval distances is printed to the console.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin sorting_and_integration
//! ```

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    run_static,
};
use ndarray::Array1;
use spline_approx::{CubicSmoothingSpline, NdSpline};

/// Number of regularly spaced base timestamps in the simulated log (`t = 0.0, 0.5, ..., 10.0`).
const BASE_SAMPLES: usize = 21;

/// Timestamps that were logged more than once (`6.0` even three times).
const RELOGGED: [f64; 3] = [2.0, 6.0, 6.0];

/// Analytical velocity `v(t)` of the simulated vehicle in m/s.
fn v_true(t: f64) -> f64 {
    10.0 * (1.0 - (-0.4 * t).exp()) + 1.5 * (0.8 * t).sin()
}

/// Analytical acceleration `a(t) = v'(t)`.
fn a_true(t: f64) -> f64 {
    4.0 * (-0.4 * t).exp() + 1.2 * (0.8 * t).cos()
}

/// Analytical jerk `a'(t) = v''(t)`.
fn jerk_true(t: f64) -> f64 {
    -1.6 * (-0.4 * t).exp() - 0.96 * (0.8 * t).sin()
}

/// Analytical travelled distance `s(t) = ∫_0^t v(τ) dτ`.
fn s_true(t: f64) -> f64 {
    10.0 * (t - (1.0 - (-0.4 * t).exp()) / 0.4) + 1.5 * (1.0 - (0.8 * t).cos()) / 0.8
}

/// Builds the simulated sensor log `(timestamps, noisy velocities)`.
///
/// The arrival order is scrambled with a coprime stride (`k * 8 mod 21` is a permutation of
/// `0..21`) and [`RELOGGED`] timestamps are appended a second time with independent noise.
fn sensor_log() -> (Vec<f64>, Vec<f64>) {
    let mut t: Vec<f64> = (0..BASE_SAMPLES)
        .map(|k| 0.5 * ((k * 8) % BASE_SAMPLES) as f64)
        .collect();
    t.extend_from_slice(&RELOGGED);

    let v: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(i, &ti)| {
            let noise = 0.35 * (i as f64 * 2.9).sin() + 0.2 * (i as f64 * 5.3).cos();
            v_true(ti) + noise
        })
        .collect();
    (t, v)
}

/// Fits the velocity spline from the unsorted, duplicated log.
///
/// Returns the automatically estimated smoothing parameter together with the owned spline.
fn fit_velocity(t: &[f64], v: &[f64]) -> spline_approx::Result<(f64, NdSpline<f64>)> {
    let fitted = CubicSmoothingSpline::new(t, v).with_sorting().build()?;
    let smooth = fitted.try_smooth()?;
    Ok((smooth, fitted.try_into_spline()?))
}

/// Opens the four-tile comparison and prints the per-interval distance table.
fn main() -> Result<(), Box<dyn Error>> {
    let (t, v) = sensor_log();
    let (smooth, spline) = fit_velocity(&t, &v)?;

    println!(
        "{} log entries -> {} unique timestamps, automatic smooth = {smooth:.4}",
        t.len(),
        spline.breaks().len()
    );

    // Exact calculus in PP form.
    let accel = spline.differentiate_n(1);
    let jerk = spline.differentiate_n(2);
    let distance = spline.antiderivative();

    // Definite integrals: distance travelled per time interval.
    println!("\n interval      integrate_1d    analytical     error");
    for (a, b) in [
        (0.0, 2.0),
        (2.0, 4.0),
        (4.0, 6.0),
        (6.0, 8.0),
        (8.0, 10.0),
        (0.0, 10.0),
    ] {
        let numeric = spline.integrate_1d(a, b)?;
        let exact = s_true(b) - s_true(a);
        println!(
            " [{a:>4.1},{b:>5.1}]   {numeric:>10.4}    {exact:>10.4}   {:>+8.4}",
            numeric - exact
        );
    }

    let ti = Array1::linspace(0.0, 10.0, 300);
    let v_fit = spline.eval_1d(&ti)?;
    let a_fit = accel.eval_1d(&ti)?;
    let j_fit = jerk.eval_1d(&ti)?;
    let s_fit = distance.eval_1d(&ti)?;

    // Tile 1: raw log (unique vs. re-logged timestamps) and fitted velocity.
    let logged_repeatedly = |ts: f64| t.iter().filter(|&&x| x == ts).count() > 1;
    let regular = Series::new(
        "Logged samples",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([110, 110, 120]),
        },
    )
    .with_points(
        t.iter()
            .zip(v.iter())
            .filter(|&(&ts, _)| !logged_repeatedly(ts))
            .map(|(&ts, &vs)| PointData::new(ts as f32, vs as f32)),
    );
    let repeated = Series::new(
        "Re-logged timestamps (merged)",
        SeriesStyle::Scatter {
            radius: 6,
            filled: false,
            color: Some([251, 140, 0]),
        },
    )
    .with_points(
        t.iter()
            .zip(v.iter())
            .filter(|&(&ts, _)| logged_repeatedly(ts))
            .map(|(&ts, &vs)| PointData::new(ts as f32, vs as f32)),
    );
    let velocity_chart = SingleChart::new("1. Unsorted log + duplicates → with_sorting() fit v(t)")
        .series(vec![
            line(
                "True v(t)",
                &ti,
                ti.iter().map(|&x| v_true(x)),
                [170, 170, 180],
                1,
            ),
            regular,
            repeated,
            line("Spline S(t)", &ti, v_fit.iter().copied(), [30, 136, 229], 3),
        ])
        .x_label("Time t [s]")
        .y_label("Velocity [m/s]")
        .with_legend_position(LegendPosition::LowerRight);

    // Tile 2: acceleration and jerk via differentiate_n.
    let derivative_chart = SingleChart::new("2. differentiate_n(1) / differentiate_n(2)")
        .series(vec![
            line(
                "True a(t)",
                &ti,
                ti.iter().map(|&x| a_true(x)),
                [170, 170, 180],
                1,
            ),
            line("Spline S'(t)", &ti, a_fit.iter().copied(), [0, 150, 136], 3),
            line(
                "True jerk",
                &ti,
                ti.iter().map(|&x| jerk_true(x)),
                [250, 100, 150],
                1,
            ),
            line(
                "Spline S''(t)",
                &ti,
                j_fit.iter().copied(),
                [142, 36, 170],
                2,
            ),
        ])
        .x_label("Time t [s]")
        .y_label("Acceleration / jerk")
        .with_legend_position(LegendPosition::UpperRight);

    // Tile 3: antiderivative = travelled distance.
    let distance_chart = SingleChart::new("3. antiderivative() = travelled distance F(t)")
        .series(vec![
            line(
                "Analytical s(t)",
                &ti,
                ti.iter().map(|&x| s_true(x)),
                [170, 170, 180],
                1,
            ),
            line("Spline F(t)", &ti, s_fit.iter().copied(), [229, 57, 53], 3),
        ])
        .x_label("Time t [s]")
        .y_label("Distance [m]")
        .with_legend_position(LegendPosition::LowerRight);

    // Tile 4: distance error.
    let error_chart = SingleChart::new("4. Distance error F(t) − s(t)")
        .series(vec![
            line("Zero", &ti, ti.iter().map(|_| 0.0), [170, 170, 170], 1),
            line(
                "F(t) − s(t)",
                &ti,
                ti.iter().zip(s_fit.iter()).map(|(&x, &f)| f - s_true(x)),
                [229, 57, 53],
                2,
            ),
        ])
        .x_label("Time t [s]")
        .y_label("Error [m]")
        .with_legend_position(LegendPosition::UpperLeft);

    let grid = MultiChart::new(vec![
        GridItem::from(velocity_chart),
        GridItem::from(derivative_chart),
        GridItem::from(distance_chart),
        GridItem::from(error_chart),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — Sorting, Calculus & Integration", grid)?;
    Ok(())
}

/// Builds a styled line [`Series`] from `xi` and an iterator of `y` values.
fn line<I: IntoIterator<Item = f64>>(
    label: &str,
    xi: &Array1<f64>,
    yi: I,
    color: [u8; 3],
    width: u32,
) -> Series {
    Series::new(
        label,
        SeriesStyle::Line {
            width,
            color: Some(color),
        },
    )
    .with_points(
        xi.iter()
            .zip(yi)
            .map(|(&xx, yy)| PointData::new(xx as f32, yy as f32)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_is_unsorted_and_has_duplicates() {
        let (t, v) = sensor_log();
        assert_eq!(t.len(), v.len());
        assert_eq!(t.len(), BASE_SAMPLES + RELOGGED.len());
        assert!(t.windows(2).any(|w| w[1] < w[0]), "log must be unsorted");
        assert_eq!(t.iter().filter(|&&x| x == 6.0).count(), 3);
        // Plain fitting must reject the raw log.
        assert!(matches!(
            CubicSmoothingSpline::new(&t, &v).build(),
            Err(spline_approx::SplineError::NonMonotonicSites)
        ));
    }

    /// The bounds below are regression guards derived from the deterministic log (observed
    /// maxima: `v` 0.46, `a` 1.22, `s` 0.52) with ~1.7x headroom; the sensor noise amplitude
    /// itself is about 0.55.
    #[test]
    fn calculus_matches_analytical_solution() -> Result<(), Box<dyn Error>> {
        let (t, v) = sensor_log();
        let (smooth, spline) = fit_velocity(&t, &v)?;
        assert!(smooth > 0.0 && smooth < 1.0);
        // Duplicates were merged: one site per base timestamp remains.
        assert_eq!(spline.breaks().len(), BASE_SAMPLES);

        let accel = spline.differentiate_n(1);
        let distance = spline.antiderivative();
        let grid = Array1::linspace(0.0, 10.0, 400);
        let v_fit = spline.eval_1d(&grid)?;
        let a_fit = accel.eval_1d(&grid)?;
        let s_fit = distance.eval_1d(&grid)?;

        let worst = |fit: &Array1<f64>, truth: fn(f64) -> f64| {
            grid.iter()
                .zip(fit.iter())
                .map(|(&x, &f)| (f - truth(x)).abs())
                .fold(0.0_f64, f64::max)
        };
        assert!(worst(&v_fit, v_true) < 0.8, "velocity error too large");
        assert!(worst(&a_fit, a_true) < 2.1, "acceleration error too large");
        assert!(worst(&s_fit, s_true) < 0.9, "distance error too large");
        Ok(())
    }

    #[test]
    fn definite_integrals_are_consistent_with_the_antiderivative() -> Result<(), Box<dyn Error>> {
        let (t, v) = sensor_log();
        let (_, spline) = fit_velocity(&t, &v)?;
        let distance = spline.antiderivative();

        // F(t0) = 0 and ∫_a^b S = F(b) - F(a) for arbitrary bounds.
        assert!(distance.eval_1d(&[0.0])?[0].abs() < 1e-12);
        for (a, b) in [(0.0, 10.0), (1.3, 7.9), (4.0, 4.5), (9.0, 2.0)] {
            let via_f = distance.eval_1d(&[b])?[0] - distance.eval_1d(&[a])?[0];
            assert!((spline.integrate_1d(a, b)? - via_f).abs() < 1e-10);
        }
        // The integral of the smoothed velocity tracks the true distance.
        let numeric = spline.integrate_1d(0.0, 10.0)?;
        assert!((numeric - s_true(10.0)).abs() < 0.9);
        Ok(())
    }
}
