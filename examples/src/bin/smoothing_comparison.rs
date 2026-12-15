//! Compares cubic smoothing splines across four smoothing regimes (`smooth = 0.0`,
//! automatic `csaps` heuristic, `smooth = 0.5`, and `smooth = 1.0` exact interpolation).
//!
//! Displays a 2×2 interactive [`cartesius::MultiChart`] grid across all four smoothing regimes.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin smoothing_comparison
//! ```

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::error::Error;
use std::f64::consts::TAU;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    run_static,
};
use ndarray::Array1;
use spline_approx::CubicSmoothingSpline;

/// Builds a 2×2 comparison dashboard for different smoothing parameters.
fn main() -> Result<(), Box<dyn Error>> {
    // Deterministic noisy samples around sin(x) + 0.35 * cos(2x).
    let n_samples = 24;
    let x: Vec<f64> = Array1::linspace(0.0, TAU, n_samples).to_vec();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let signal = xi.sin() + 0.35 * (2.0 * xi).cos();
            let noise = 0.22 * ((i as f64 * 2.37).sin() + 0.5 * (i as f64 * 5.13).cos());
            signal + noise
        })
        .collect();

    let xi = Array1::linspace(0.0, TAU, 240);
    let y_true: Vec<f64> = xi
        .iter()
        .map(|&v| v.sin() + 0.35 * (2.0 * v).cos())
        .collect();

    let c_linear = build_panel(
        "1. Linear Regression (smooth = 0.0)",
        &x,
        &y,
        &xi,
        &y_true,
        Some(0.0),
    )?;
    let c_auto = build_panel(
        "2. Auto Smoothing (csaps heuristic)",
        &x,
        &y,
        &xi,
        &y_true,
        None,
    )?;
    let c_mid = build_panel(
        "3. Balanced Smoothing (smooth = 0.50)",
        &x,
        &y,
        &xi,
        &y_true,
        Some(0.5),
    )?;
    let c_interp = build_panel(
        "4. Natural Interpolation (smooth = 1.0)",
        &x,
        &y,
        &xi,
        &y_true,
        Some(1.0),
    )?;

    let grid = MultiChart::new(vec![
        GridItem::from(c_linear),
        GridItem::from(c_auto),
        GridItem::from(c_mid),
        GridItem::from(c_interp),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — Smoothing Parameter Comparison", grid)?;
    Ok(())
}

/// Fits a spline with the given optional `smooth` parameter and returns a plotted tile.
fn build_panel(
    title: &str,
    x: &[f64],
    y: &[f64],
    xi: &Array1<f64>,
    y_true: &[f64],
    smooth: Option<f64>,
) -> spline_approx::Result<SingleChart> {
    let builder = CubicSmoothingSpline::new(x, y);
    let builder = match smooth {
        Some(p) => builder.with_smooth(p),
        None => builder,
    };
    let fitted = builder.build()?;
    let used_p = fitted.try_smooth()?;
    let yi = fitted.eval_1d(xi)?;

    let raw_series = Series::new(
        "Noisy samples",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([120, 120, 130]),
        },
    )
    .with_points(
        x.iter()
            .zip(y.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    let truth_series = Series::new(
        "True signal",
        SeriesStyle::Line {
            width: 1,
            color: Some([160, 160, 175]),
        },
    )
    .with_points(
        xi.iter()
            .zip(y_true.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    let spline_series = Series::new(
        format!("Spline (p = {used_p:.3})"),
        SeriesStyle::Line {
            width: 3,
            color: Some([25, 118, 210]),
        },
    )
    .with_points(
        xi.iter()
            .zip(yi.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    Ok(SingleChart::new(title)
        .series(vec![truth_series, raw_series, spline_series])
        .x_label("x")
        .y_label("y")
        .with_legend_position(LegendPosition::UpperRight))
}
