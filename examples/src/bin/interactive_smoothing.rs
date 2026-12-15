//! Interactive smoothing playground with a live `smooth` slider (`0.0 ..= 1.0`).
//!
//! Drag the slider to see the cubic smoothing spline `S(x)` and its exact first derivative
//! `S'(x)` update in real time, or click **Auto Smooth** to snap to the `csaps` heuristic.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin interactive_smoothing
//! ```

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
};
use iced::widget::{Column, Row, button, container, slider, text};
use iced::{Alignment, Element, Length};
use ndarray::Array1;
use spline_approx::CubicSmoothingSpline;

/// Launches the interactive smoothing-parameter explorer window.
fn main() -> iced::Result {
    iced::application(
        InteractiveSplineApp::new,
        InteractiveSplineApp::update,
        InteractiveSplineApp::view,
    )
    .title("spline-approx — Interactive Smoothing Explorer")
    .antialiasing(true)
    .run()
}

/// Messages emitted by the interactive toolbar controls.
#[derive(Debug, Clone, Copy)]
enum Message {
    /// User dragged the smoothing slider to a new `p` in `[0.0, 1.0]`.
    SmoothChanged(f64),
    /// Recomputes and applies the automatic `csaps` trace-ratio smoothing parameter.
    UseAutoSmooth,
    /// Resets pan/zoom on both charts.
    ResetViews,
}

/// Application state holding the sample dataset, current smoothing value, and live [`MultiChart`].
struct InteractiveSplineApp {
    x: Vec<f64>,
    y: Vec<f64>,
    xi: Array1<f64>,
    smooth: f64,
    auto_smooth: f64,
    last_error: Option<String>,
    multi_chart: MultiChart,
}

impl InteractiveSplineApp {
    /// Initializes sample data, computes the auto-smooth baseline, and constructs the charts.
    fn new() -> Self {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0];
        let y = vec![2.3, 3.5, 3.3, 1.2, 4.5, 6.2, 1.1, 5.6, 7.2, 1.5];
        let xi = Array1::linspace(1.0, 9.0, 200);

        let (auto_smooth, spline_pts, deriv_pts, last_error) = match init_auto_curves(&x, &y, &xi) {
            Ok((p, s0, s1)) => (p, s0, s1, None),
            Err(err) => (0.5, Vec::new(), Vec::new(), Some(err.to_string())),
        };

        let raw_series = Series::new(
            "Data points",
            SeriesStyle::Scatter {
                radius: 5,
                filled: true,
                color: Some([229, 57, 53]),
            },
        )
        .with_points(
            x.iter()
                .zip(y.iter())
                .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32)),
        );

        let spline_series = Series::new(
            "Spline S(x)",
            SeriesStyle::Line {
                width: 3,
                color: Some([30, 136, 229]),
            },
        )
        .with_points(spline_pts);

        let deriv_series = Series::new(
            "First derivative S'(x)",
            SeriesStyle::Line {
                width: 2,
                color: Some([0, 150, 136]),
            },
        )
        .with_points(deriv_pts);

        let top_chart = SingleChart::new("Cubic Smoothing Spline S(x)")
            .series(vec![raw_series, spline_series])
            .x_label("x")
            .y_label("y")
            .with_legend_position(LegendPosition::UpperLeft);

        let bottom_chart = SingleChart::new("Exact First Derivative S'(x)")
            .series(vec![deriv_series])
            .x_label("x")
            .y_label("dy / dx")
            .with_legend_position(LegendPosition::UpperLeft);

        let multi_chart = MultiChart::new(vec![
            GridItem::from(top_chart),
            GridItem::from(bottom_chart),
        ])
        .with_columns(1)
        .with_theme(ChartTheme::light());

        Self {
            x,
            y,
            xi,
            smooth: auto_smooth,
            auto_smooth,
            last_error,
            multi_chart,
        }
    }

    /// Recomputes both curves and pushes the updated points into the [`MultiChart`].
    fn recompute(&mut self) {
        match evaluate_curves(&self.x, &self.y, &self.xi, self.smooth) {
            Ok((spline_pts, deriv_pts)) => {
                if let Err(err) = self.multi_chart.set_series_data(0, 1, spline_pts) {
                    self.last_error = Some(err.to_string());
                    return;
                }
                if let Err(err) = self.multi_chart.set_series_data(1, 0, deriv_pts) {
                    self.last_error = Some(err.to_string());
                    return;
                }
                self.last_error = None;
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
            }
        }
    }

    /// Handles UI events from the slider and toolbar buttons.
    fn update(&mut self, message: Message) {
        match message {
            Message::SmoothChanged(value) => {
                self.smooth = value.clamp(0.0, 1.0);
                self.recompute();
            }
            Message::UseAutoSmooth => {
                self.smooth = self.auto_smooth;
                self.recompute();
            }
            Message::ResetViews => {
                self.multi_chart.reset_all_2d_views();
            }
        }
    }

    /// Renders the control bar above the live spline & derivative charts.
    fn view(&self) -> Element<'_, Message> {
        let controls = Row::new()
            .spacing(12)
            .align_y(Alignment::Center)
            .push(text(format!("smooth = {:.3}", self.smooth)).width(Length::Fixed(130.0)))
            .push(
                slider(0.0..=1.0, self.smooth, Message::SmoothChanged)
                    .step(0.005)
                    .width(Length::Fill),
            )
            .push(
                button(text(format!("Auto ({:.3})", self.auto_smooth)))
                    .on_press(Message::UseAutoSmooth),
            )
            .push(button(text("Reset Views")).on_press(Message::ResetViews));

        let mut content = Column::new().spacing(10).push(controls);
        if let Some(err) = &self.last_error {
            content = content.push(text(format!("Error: {err}")));
        }
        content = content
            .push(self.multi_chart.to_element())
            .width(Length::Fill)
            .height(Length::Fill);

        container(content)
            .padding(12)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

/// Computes the automatic `csaps` smoothing parameter and initial `(S(xi), S'(xi))` curves.
fn init_auto_curves(
    x: &[f64],
    y: &[f64],
    xi: &Array1<f64>,
) -> spline_approx::Result<(f64, Vec<PointData>, Vec<PointData>)> {
    let built = CubicSmoothingSpline::new(x, y).build()?;
    let auto_smooth = built.try_smooth()?;
    let spline = built.try_into_spline()?;
    let (s0, s1) = eval_spline_and_deriv(&spline, xi)?;
    Ok((auto_smooth, s0, s1))
}

/// Fits a spline for `smooth` via `fit()` and returns `(S(xi), S'(xi))` as [`PointData`] vectors.
fn evaluate_curves(
    x: &[f64],
    y: &[f64],
    xi: &Array1<f64>,
    smooth: f64,
) -> spline_approx::Result<(Vec<PointData>, Vec<PointData>)> {
    let spline = CubicSmoothingSpline::new(x, y).with_smooth(smooth).fit()?;
    eval_spline_and_deriv(&spline, xi)
}

/// Evaluates `S(xi)` and `S'(xi)` via `eval_1d()` and maps them to [`PointData`].
fn eval_spline_and_deriv(
    spline: &spline_approx::NdSpline<f64>,
    xi: &Array1<f64>,
) -> spline_approx::Result<(Vec<PointData>, Vec<PointData>)> {
    let s0 = spline.eval_1d(xi)?;
    let s1 = spline.differentiate().eval_1d(xi)?;

    let spline_pts = xi
        .iter()
        .zip(s0.iter())
        .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32))
        .collect();

    let deriv_pts = xi
        .iter()
        .zip(s1.iter())
        .map(|(&xx, &yy)| PointData::new(xx as f32, yy as f32))
        .collect();

    Ok((spline_pts, deriv_pts))
}
