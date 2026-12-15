//! Demonstrates multi-dimensional smoothing (`Array2` along `Axis(0)`) in a single fit.
//!
//! Displays two side-by-side charts:
//! - **Left:** Three simultaneous sensor channels stored as columns of an `(N, 3)` `Array2`,
//!   smoothed in one `CubicSmoothingSpline::new(&t, &channels).with_axis(Axis(0))` call.
//! - **Right:** A noisy 2-D parametric spiral trajectory `(x(t), y(t))` stored as an `(N, 2)`
//!   `Array2`, smoothed jointly via `fit()` as a vector-valued [`spline_approx::NdSpline`] and
//!   plotted in the XY plane.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin multidim_curves
//! ```

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::error::Error;
use std::f64::consts::TAU;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    run_static,
};
use ndarray::{Array1, Array2, Axis};
use spline_approx::CubicSmoothingSpline;

/// Builds and renders the two multi-dimensional spline charts.
fn main() -> Result<(), Box<dyn Error>> {
    let channels_chart = make_multichannel_chart()?;
    let trajectory_chart = make_parametric_2d_chart()?;

    let grid = MultiChart::new(vec![
        GridItem::from(channels_chart),
        GridItem::from(trajectory_chart),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — Multi-Dimensional Splines (N-D)", grid)?;
    Ok(())
}

/// Fits three sensor channels stored column-wise in an `(N, 3)` matrix along `Axis(0)`.
fn make_multichannel_chart() -> spline_approx::Result<SingleChart> {
    let n = 30;
    let t = Array1::linspace(0.0_f64, 10.0, n);
    let mut y = Array2::<f64>::zeros((n, 3));

    for (i, &ti) in t.iter().enumerate() {
        let noise_a = 0.14 * (i as f64 * 2.7).sin();
        let noise_b = 0.14 * (i as f64 * 3.9).cos();
        let noise_c = 0.12 * (i as f64 * 5.3).sin();

        y[[i, 0]] = (0.7 * ti).sin() + 1.5 + noise_a;
        y[[i, 1]] = (0.5 * ti).cos() * 0.9 + noise_b;
        y[[i, 2]] = -1.2 + 0.15 * ti - 0.012 * ti * ti + noise_c;
    }

    let fitted = CubicSmoothingSpline::new(&t, &y)
        .with_axis(Axis(0))
        .with_smooth(0.55)
        .build()?;

    let ti = Array1::linspace(0.0_f64, 10.0, 200);
    let yi = fitted.approximate(&ti)?;

    let colors = [[30, 136, 229], [229, 57, 53], [67, 160, 71]];
    let names = ["Channel A", "Channel B", "Channel C"];
    let mut series = Vec::with_capacity(6);

    for ch in 0..3 {
        series.push(
            Series::new(
                format!("{} (raw)", names[ch]),
                SeriesStyle::Scatter {
                    radius: 3,
                    filled: true,
                    color: Some(colors[ch]),
                },
            )
            .with_points(
                t.iter()
                    .zip(y.column(ch).iter())
                    .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
            ),
        );

        series.push(
            Series::new(
                format!("{} (spline)", names[ch]),
                SeriesStyle::Line {
                    width: 2,
                    color: Some(colors[ch]),
                },
            )
            .with_points(
                ti.iter()
                    .zip(yi.column(ch).iter())
                    .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
            ),
        );
    }

    Ok(SingleChart::new("1. Three-Channel Fit via Axis(0)")
        .series(series)
        .x_label("Time t")
        .y_label("Amplitude")
        .with_legend_position(LegendPosition::LowerLeft))
}

/// Fits a 2-D parametric curve `(x(t), y(t))` jointly via `fit()` + `try_approximate()`.
fn make_parametric_2d_chart() -> spline_approx::Result<SingleChart> {
    let n = 36;
    let t = Array1::linspace(0.0_f64, TAU * 1.5, n);
    let mut xy = Array2::<f64>::zeros((n, 2));

    for (i, &ti) in t.iter().enumerate() {
        let r = 0.6 + 0.35 * ti;
        let dx = 0.22 * (i as f64 * 4.1).sin();
        let dy = 0.22 * (i as f64 * 2.9).cos();
        xy[[i, 0]] = r * ti.cos() + dx;
        xy[[i, 1]] = r * ti.sin() + dy;
    }

    let spline = CubicSmoothingSpline::new(&t, &xy)
        .with_axis(Axis(0))
        .with_smooth(0.6)
        .fit()?;

    let ti = Array1::linspace(0.0_f64, TAU * 1.5, 320);
    let xyi = spline.try_approximate(&ti)?;

    let raw_pts = Series::new(
        "Noisy waypoints",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([229, 57, 53]),
        },
    )
    .with_points((0..n).map(|i| PointData::new(xy[[i, 0]] as f32, xy[[i, 1]] as f32)));

    let smooth_path = Series::new(
        "Smoothed trajectory (x(t), y(t))",
        SeriesStyle::Line {
            width: 3,
            color: Some([30, 136, 229]),
        },
    )
    .with_points((0..ti.len()).map(|i| PointData::new(xyi[[0, i]] as f32, xyi[[1, i]] as f32)));

    Ok(
        SingleChart::new("2. Parametric 2-D Trajectory (x(t), y(t))")
            .series(vec![raw_pts, smooth_path])
            .x_label("x(t)")
            .y_label("y(t)")
            .with_legend_position(LegendPosition::UpperLeft),
    )
}
