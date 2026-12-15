//! Demonstrates inverse-variance weighted smoothing (`with_weights`) in the presence of
//! high-uncertainty outlier measurements.
//!
//! Top tile: Raw measurements with `±σ` vertical error bars, comparing an unweighted spline
//! against a weighted spline (`w_i = 1 / σ_i²`) that naturally down-weights the noisy outliers.
//! Bottom tile: Fit residuals (`y_i - S(x_i)`) at each measurement site.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin weighted_and_outliers
//! ```

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    run_static,
};
use ndarray::Array1;
use spline_approx::CubicSmoothingSpline;

/// Launches the weighted-vs-unweighted outlier smoothing comparison.
fn main() -> iced::Result {
    let x: Vec<f64> = (0..18).map(|i| i as f64 * 0.5).collect();

    // True underlying exponential relaxation curve + small noise, plus two strong outliers.
    let mut y: Vec<f64> = Vec::with_capacity(x.len());
    let mut sigma: Vec<f64> = Vec::with_capacity(x.len());

    for (i, &t) in x.iter().enumerate() {
        let base = 1.0 + 4.5 * (-0.32 * t).exp() + 0.35 * (0.8 * t).sin();
        let (val, err) = match i {
            5 => (base + 2.1, 1.8),  // high-uncertainty upward outlier
            12 => (base - 1.7, 1.5), // high-uncertainty downward outlier
            _ => {
                let jitter = 0.08 * ((i as f64 * 3.1).sin());
                (base + jitter, 0.12)
            }
        };
        y.push(val);
        sigma.push(err);
    }

    // Inverse-variance weights w_i = 1 / sigma_i^2.
    let weights: Vec<f64> = sigma.iter().map(|&s| 1.0 / (s * s)).collect();

    let xi = Array1::linspace(0.0, 8.5, 220);

    let unweighted = CubicSmoothingSpline::new(&x, &y)
        .with_smooth(0.65)
        .build()
        .expect("unweighted fit succeeds");

    let weighted = CubicSmoothingSpline::new(&x, &y)
        .with_weights(&weights)
        .with_smooth(0.65)
        .build()
        .expect("weighted fit succeeds");

    let yi_unweighted = unweighted.approximate(&xi).expect("eval unweighted");
    let yi_weighted = weighted.approximate(&xi).expect("eval weighted");

    let at_x_unweighted = unweighted.approximate(&x).expect("eval unweighted at x");
    let at_x_weighted = weighted.approximate(&x).expect("eval weighted at x");

    // Top chart: measurements with ±σ bars and both splines.
    let raw_series = Series::new(
        "Measurements (±σ)",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([66, 66, 66]),
        },
    )
    .with_points(
        x.iter()
            .zip(y.iter())
            .zip(sigma.iter())
            .map(|((&xx, &yy), &err)| PointData::new(xx as f32, yy as f32).with_y_err(err as f32)),
    );

    let unweighted_series = Series::new(
        "Unweighted spline",
        SeriesStyle::Line {
            width: 2,
            color: Some([229, 57, 53]),
        },
    )
    .with_points(
        xi.iter()
            .zip(yi_unweighted.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    let weighted_series = Series::new(
        "Weighted spline (w = 1/σ²)",
        SeriesStyle::Line {
            width: 3,
            color: Some([0, 137, 123]),
        },
    )
    .with_points(
        xi.iter()
            .zip(yi_weighted.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    let fit_chart = SingleChart::new("1. Weighted vs. Unweighted Cubic Smoothing Spline")
        .series(vec![raw_series, unweighted_series, weighted_series])
        .x_label("Time t")
        .y_label("Signal y")
        .with_legend_position(LegendPosition::UpperRight);

    // Bottom chart: residuals y_i - S(x_i) at each site.
    let res_unweighted = Series::new(
        "Unweighted residual",
        SeriesStyle::Scatter {
            radius: 4,
            filled: false,
            color: Some([229, 57, 53]),
        },
    )
    .with_points(
        x.iter()
            .zip(y.iter())
            .zip(at_x_unweighted.iter())
            .map(|((&xx, &yy), &fit)| PointData::new(xx as f32, (yy - fit) as f32)),
    );

    let res_weighted = Series::new(
        "Weighted residual",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([0, 137, 123]),
        },
    )
    .with_points(
        x.iter()
            .zip(y.iter())
            .zip(at_x_weighted.iter())
            .map(|((&xx, &yy), &fit)| PointData::new(xx as f32, (yy - fit) as f32)),
    );

    let zero_line = Series::new(
        "Zero",
        SeriesStyle::Line {
            width: 1,
            color: Some([170, 170, 170]),
        },
    )
    .with_points([PointData::new(0.0, 0.0), PointData::new(8.5, 0.0)]);

    let residual_chart = SingleChart::new("2. Pointwise Residuals (y − S(x))")
        .series(vec![zero_line, res_unweighted, res_weighted])
        .x_label("Time t")
        .y_label("Residual")
        .with_legend_position(LegendPosition::UpperRight);

    let grid = MultiChart::new(vec![
        GridItem::from(fit_chart),
        GridItem::from(residual_chart),
    ])
    .with_columns(1)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — Weighted Smoothing & Outliers", grid)
}
