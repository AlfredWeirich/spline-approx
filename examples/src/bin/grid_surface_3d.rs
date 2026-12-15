//! 2-D tensor-product surface smoothing showcase using [`spline_approx::GridCubicSmoothingSpline`]
//! and interactive 3-D surfaces ([`cartesius::Surface3D`] + [`cartesius::Chart3D`]).
//!
//! Displays a rotatable 2×2 3-D dashboard:
//! 1. **True Underlying Field + Noisy 12×12 Sensor Grid** (`Series3D` markers)
//! 2. **Auto-Smoothed `GridSpline` Surface** evaluated on a fine 48×48 mesh
//! 3. **Unsmoothed Bicubic Interpolant (`smooth = 1.0`)** rippling through the noisy samples
//! 4. **Exact Partial Derivative Surface `∂S / ∂x`** computed via `differentiate_axis(Axis(0))`
//!
//! Rotate any 3-D tile with left-drag, pan with right-drag or `Shift`+left-drag, zoom with the
//! scroll wheel, and double-click to reset orientation.
//!
//! Run with:
//! ```bash
//! cargo run -p spline-approx-examples --bin grid_surface_3d
//! ```

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::error::Error;

use cartesius::{
    Chart3D, ChartTheme, ColorMap, GridItem, LegendPosition, MultiChart, Point3D, Series3D,
    SeriesStyle, Surface3D, run_static,
};
use ndarray::{Array1, Array2, Axis};
use spline_approx::GridCubicSmoothingSpline;

/// True analytical twin-peak surface `f(x, y)` on `[-3, 3] × [-3, 3]`.
fn true_field(x: f64, y: f64) -> f64 {
    let peak_pos = 1.35 * (-0.48 * ((x - 1.0).powi(2) + (y - 0.8).powi(2))).exp();
    let peak_neg = -1.10 * (-0.55 * ((x + 1.1).powi(2) + (y + 0.9).powi(2))).exp();
    let ripple = 0.20 * (1.3 * x).cos() * (1.3 * y).sin();
    peak_pos + peak_neg + ripple
}

/// Deterministic pseudo-random measurement noise for grid index `(i, j)`.
fn sample_noise(i: usize, j: usize) -> f64 {
    let phase_a = (i as f64 * 2.71 + j as f64 * 1.93).sin();
    let phase_b = (i as f64 * 5.17 - j as f64 * 3.41).cos();
    0.16 * phase_a + 0.09 * phase_b
}

/// Converts a `(nx, ny)` `Array2<f64>` evaluated on `xi × yi` into a [`cartesius::Surface3D`].
fn array2_to_surface(
    label: impl Into<String>,
    xi: &Array1<f64>,
    yi: &Array1<f64>,
    zi: &Array2<f64>,
    colormap: ColorMap,
) -> Result<Surface3D, Box<dyn Error>> {
    let nx = xi.len();
    let ny = yi.len();
    let x_coords: Vec<f32> = xi.iter().map(|&v| v as f32).collect();
    let y_coords: Vec<f32> = yi.iter().map(|&v| v as f32).collect();

    // Surface3D::try_from_grid expects row-major z[iy * nx + ix].
    let mut z_values = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            z_values.push(zi[[ix, iy]] as f32);
        }
    }

    let surface = Surface3D::try_from_grid(label, x_coords, y_coords, z_values)
        .ok_or("invalid grid dimensions for Surface3D")?
        .with_colormap(colormap)
        .with_wireframe(true)
        .with_alpha(0.90);
    Ok(surface)
}

/// Builds a 3-D scatter [`Series3D`] from the noisy coarse `(x, y, z_noisy)` measurements.
fn make_noisy_scatter(x: &Array1<f64>, y: &Array1<f64>, z_noisy: &Array2<f64>) -> Series3D {
    let mut pts = Vec::with_capacity(x.len() * y.len());
    for (ix, &xv) in x.iter().enumerate() {
        for (iy, &yv) in y.iter().enumerate() {
            pts.push(Point3D::new(xv as f32, yv as f32, z_noisy[[ix, iy]] as f32));
        }
    }

    Series3D::new(
        "Noisy 12×12 samples",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([229, 57, 53]),
        },
    )
    .with_points(pts)
}

/// Fits 2-D grid smoothing splines and opens the 2×2 3-D surface comparison viewer.
fn main() -> Result<(), Box<dyn Error>> {
    // Coarse 12×12 measurement grid.
    let x = Array1::linspace(-3.0_f64, 3.0, 12);
    let y = Array1::linspace(-3.0_f64, 3.0, 12);
    let z_noisy = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        true_field(x[i], y[j]) + sample_noise(i, j)
    });

    // Fine 48×48 evaluation mesh.
    let xi = Array1::linspace(-3.0_f64, 3.0, 48);
    let yi = Array1::linspace(-3.0_f64, 3.0, 48);
    let z_true_fine =
        Array2::from_shape_fn((xi.len(), yi.len()), |(i, j)| true_field(xi[i], yi[j]));

    // 1. Auto-smoothed tensor-product GridSpline (csaps heuristic per axis).
    let auto_built = GridCubicSmoothingSpline::new([&x, &y], &z_noisy).build()?;
    let auto_p = auto_built.try_smooth()?;
    let (px, py) = match auto_p {
        [p0, p1, ..] => (*p0, *p1),
        _ => (0.0, 0.0),
    };
    let auto_spline = auto_built.clone().try_into_spline()?;
    let z_auto_fine = auto_spline.eval_2d(&xi, &yi)?;

    // 2. Exact bicubic surface interpolant (smooth = 1.0) on noisy data.
    let interp_spline = GridCubicSmoothingSpline::new([&x, &y], &z_noisy)
        .with_smooth(1.0)
        .fit()?;
    let z_interp_fine = interp_spline.eval_2d(&xi, &yi)?;

    // 3. Exact partial derivative surface ∂S / ∂x of the smoothed spline.
    let dz_dx_spline = auto_spline.differentiate_axis(Axis(0))?;
    let dz_dx_fine = dz_dx_spline.eval_2d(&xi, &yi)?;

    // Build the four 3-D tiles.
    let chart_true = Chart3D::new("1. True Surface f(x, y) + Noisy 12×12 Grid")
        .with_surfaces(vec![array2_to_surface(
            "True f(x, y)",
            &xi,
            &yi,
            &z_true_fine,
            ColorMap::Viridis,
        )?])
        .series(vec![make_noisy_scatter(&x, &y, &z_noisy)])
        .labels("X", "Y", "Z")
        .view_orientation(0.58, 0.68)
        .with_legend_position(LegendPosition::UpperLeft);

    let chart_auto = Chart3D::new(format!("2. Smoothed GridSpline (px={px:.2}, py={py:.2})"))
        .with_surfaces(vec![array2_to_surface(
            "Smoothed S(x, y)",
            &xi,
            &yi,
            &z_auto_fine,
            ColorMap::Viridis,
        )?])
        .series(vec![make_noisy_scatter(&x, &y, &z_noisy)])
        .labels("X", "Y", "Z")
        .view_orientation(0.58, 0.68)
        .with_legend_position(LegendPosition::UpperLeft);

    let chart_interp = Chart3D::new("3. Unsmoothed Interpolant (smooth = 1.0)")
        .with_surfaces(vec![array2_to_surface(
            "Interpolated (p = 1.0)",
            &xi,
            &yi,
            &z_interp_fine,
            ColorMap::Turbo,
        )?])
        .labels("X", "Y", "Z")
        .view_orientation(0.58, 0.68)
        .with_legend_position(LegendPosition::UpperLeft);

    let chart_deriv = Chart3D::new("4. Partial Derivative Surface ∂S / ∂x")
        .with_surfaces(vec![array2_to_surface(
            "∂S(x, y) / ∂x",
            &xi,
            &yi,
            &dz_dx_fine,
            ColorMap::Plasma,
        )?])
        .labels("X", "Y", "∂Z / ∂X")
        .view_orientation(0.58, 0.68)
        .with_legend_position(LegendPosition::UpperLeft);

    let grid = MultiChart::new(vec![
        GridItem::from(chart_true),
        GridItem::from(chart_auto),
        GridItem::from(chart_interp),
        GridItem::from(chart_deriv),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::light());

    run_static("spline-approx — 2-D Grid / 3-D Surface Smoothing", grid)?;
    Ok(())
}
