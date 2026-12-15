//! Demonstrates exact piecewise-polynomial differentiation via [`spline_approx::NdSpline::differentiate`].
//!
//! Fits a natural cubic smoothing spline to a damped oscillation `f(x) = exp(-0.25x) * sin(2x)`
//! and plots three stacked panels:
//! 1. Raw samples, true signal `f(x)`, and fitted spline `S(x)`
//! 2. First derivative `S'(x)` compared against analytical `f'(x)`
//! 3. Second derivative `S''(x)` compared against analytical `f''(x)` (notice natural BCs `S'' = 0` at endpoints)
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin derivatives
//! ```

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    run_static,
};
use ndarray::Array1;
use spline_approx::CubicSmoothingSpline;

/// Analytical signal `f(x) = exp(-a*x) * sin(w*x)`.
fn f_val(x: f64) -> f64 {
    (-0.25 * x).exp() * (2.0 * x).sin()
}

/// Analytical first derivative `f'(x)`.
fn f_d1(x: f64) -> f64 {
    let e = (-0.25 * x).exp();
    e * (2.0 * (2.0 * x).cos() - 0.25 * (2.0 * x).sin())
}

/// Analytical second derivative `f''(x)`.
fn f_d2(x: f64) -> f64 {
    let e = (-0.25 * x).exp();
    e * (-3.9375 * (2.0 * x).sin() - (2.0 * x).cos())
}

/// Plots `S(x)`, `S'(x)`, and `S''(x)` alongside their analytical references.
fn main() -> iced::Result {
    let x = Array1::linspace(0.0, 8.0, 45);
    let y: Array1<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| f_val(v) + 0.025 * (i as f64 * 1.9).sin())
        .collect();

    let spline = CubicSmoothingSpline::new(&x, &y)
        .with_smooth(0.95)
        .build()
        .expect("fit succeeds")
        .into_spline()
        .expect("spline present");

    let d1_spline = spline.differentiate();
    let d2_spline = d1_spline.differentiate();

    let xi = Array1::linspace(0.0, 8.0, 300);
    let s0 = spline.approximate(&xi);
    let s1 = d1_spline.approximate(&xi);
    let s2 = d2_spline.approximate(&xi);

    // Panel 1: S(x)
    let raw_pts = Series::new(
        "Samples",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([110, 110, 120]),
        },
    )
    .with_points(
        x.iter()
            .zip(y.iter())
            .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
    );

    let s0_chart = SingleChart::new("1. Fitted Spline S(x)")
        .series(vec![
            make_line(
                "True f(x)",
                &xi,
                xi.iter().map(|&v| f_val(v)),
                [170, 170, 180],
                1,
            ),
            raw_pts,
            make_line(
                "Spline S(x)",
                &xi,
                s0.row(0).iter().copied(),
                [30, 136, 229],
                3,
            ),
        ])
        .x_label("x")
        .y_label("S(x)")
        .with_legend_position(LegendPosition::UpperRight);

    // Panel 2: S'(x)
    let s1_chart = SingleChart::new("2. First Derivative S'(x)")
        .series(vec![
            make_line(
                "True f'(x)",
                &xi,
                xi.iter().map(|&v| f_d1(v)),
                [170, 170, 180],
                1,
            ),
            make_line(
                "Spline S'(x)",
                &xi,
                s1.row(0).iter().copied(),
                [0, 150, 136],
                3,
            ),
        ])
        .x_label("x")
        .y_label("S'(x)")
        .with_legend_position(LegendPosition::UpperRight);

    // Panel 3: S''(x)
    let s2_chart =
        SingleChart::new("3. Second Derivative S''(x)  [Natural BCs: S''(0) = S''(8) = 0]")
            .series(vec![
                make_line(
                    "True f''(x)",
                    &xi,
                    xi.iter().map(|&v| f_d2(v)),
                    [170, 170, 180],
                    1,
                ),
                make_line(
                    "Spline S''(x)",
                    &xi,
                    s2.row(0).iter().copied(),
                    [142, 36, 170],
                    3,
                ),
            ])
            .x_label("x")
            .y_label("S''(x)")
            .with_legend_position(LegendPosition::UpperRight);

    let grid = MultiChart::new(vec![
        GridItem::from(s0_chart),
        GridItem::from(s1_chart),
        GridItem::from(s2_chart),
    ])
    .with_columns(1)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — Exact Spline Derivatives", grid)
}

/// Helper to construct a styled line [`Series`] from `xi` and an iterator of `y` values.
fn make_line<I: IntoIterator<Item = f64>>(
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
