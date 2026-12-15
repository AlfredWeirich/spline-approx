# `spline-approx`

[![Crates.io](https://img.shields.io/crates/v/spline-approx.svg)](https://crates.io/crates/spline-approx)
[![Docs.rs](https://docs.rs/spline-approx/badge.svg)](https://docs.rs/spline-approx)
[![CI](https://github.com/AlfredWeirich/spline-approx/actions/workflows/ci.yml/badge.svg)](https://github.com/AlfredWeirich/spline-approx/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/spline-approx.svg)](LICENSE-MIT)

Natural cubic smoothing splines in piecewise-polynomial (`PP`) form on top of `ndarray`.

![Spline smoothing demo](https://raw.githubusercontent.com/AlfredWeirich/spline-approx/v0.4.0/assets/SplineDemo.gif)
![2D Splines](https://raw.githubusercontent.com/AlfredWeirich/spline-approx/v0.4.0/assets/2D_Spline.png)

## Features

- **1-D and N-D smoothing splines** along any chosen array `Axis` via `CubicSmoothingSpline`.
- **2-D surface & N-D rectilinear grid smoothing** (`z = S(x, y)`, `v = S(x, y, z)`, …) via
  `GridCubicSmoothingSpline` and owned `GridSpline<T, D>`, supporting per-axis smoothing, per-axis
  weights, zero-allocation 2-D `eval_point`, and exact partial derivatives (`differentiate_axis`).
- **Optional pointwise weights** (`w_i > 0`) and smoothing parameter `smooth` in `[0, 1]`
  (automatically estimated via the `csaps` trace-ratio heuristic when omitted).
- **Exact direct edge cases**: `smooth = 1.0` for natural cubic interpolation, `smooth = 0.0` via
  numerically well-conditioned `O(N)` weighted linear regression.
- **Fast native solver**: dedicated `O(N)` symmetric pentadiagonal `L D L^T` solver with zero
  sparse-matrix or thread-pool dependencies (`ndarray`, `num-traits`, `thiserror` only).
- **Owned, lifetime-free `NdSpline<T>`** (`Send + Sync + 'static`): fit directly via `.fit()?`,
  evaluate 1-D curves via `.eval_1d(&xi)?` or N-D curves via `.try_approximate(&xi)?` using binary
  search + Horner's scheme (`mul_add`), and compute exact polynomial derivatives with
  `differentiate()`.
- **Panic-free library core**: all constructors, builders, and evaluators validate their inputs
  and return structured [`SplineError`] results with zero `.unwrap()` / `.expect()` calls.

## Mathematical Formulation

Given strictly increasing data sites *x*<sub>0</sub> < *x*<sub>1</sub> < … < *x*<sub>*N*−1</sub>,
sample values *y*<sub>*i*</sub>, strictly positive weights *w*<sub>*i*</sub> > 0, and smoothing
parameter *p* ∈ [0, 1], `CubicSmoothingSpline` computes the natural cubic spline *S* minimizing:

```text
p · ∑ (i = 0..N-1) w_i · (y_i - S(x_i))²  +  (1 - p) · ∫[x_0 .. x_{N-1}] (S''(t))² dt
```

> **Scale note:** For intermediate values `0 < p < 1`, the effective smoothing strength depends on
> the numerical scale of `x` and `weights`. If you want scale-invariant smoothing without manual
> tuning, omit `.with_smooth(...)` to use the automatic trace-ratio estimate.

## Quickstart

### 1-D Smoothing
```rust
use spline_approx::CubicSmoothingSpline;

fn main() -> spline_approx::Result<()> {
    let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
    let y = vec![0.0_f64, 0.9, 1.8, 3.1, 3.9];

    let spline = CubicSmoothingSpline::new(&x, &y)
        .with_smooth(0.85)
        .fit()?;

    let xi = vec![0.5, 1.5, 2.5, 3.5];
    let yi = spline.eval_1d(&xi)?;
    println!("Smoothed values: {yi:?}");
    Ok(())
}
```

### Multi-Dimensional Fitting & Owned `NdSpline`
```rust
use ndarray::{array, Axis};
use spline_approx::{CubicSmoothingSpline, NdSpline};

fn fit_curves() -> spline_approx::Result<NdSpline<f64>> {
    let x = array![0.0, 1.0, 2.0, 3.0];
    let y = array![
        [0.0, 1.0],
        [1.0, 2.0],
        [4.0, 5.0],
        [9.0, 10.0],
    ];

    CubicSmoothingSpline::new(&x, &y)
        .with_axis(Axis(0))
        .with_smooth(1.0)
        .fit()
}

fn main() -> spline_approx::Result<()> {
    let spline = fit_curves()?;
    let first_deriv = spline.differentiate();
    let dy = first_deriv.try_approximate(&[1.5])?;
    println!("First derivative at x=1.5: {dy:?}");
    Ok(())
}
```

### 2-D Surface / N-D Grid Smoothing
```rust
use ndarray::{Array1, Array2, Axis};
use spline_approx::GridCubicSmoothingSpline;

fn main() -> spline_approx::Result<()> {
    let x = Array1::linspace(-2.0_f64, 2.0, 12);
    let y = Array1::linspace(-2.0_f64, 2.0, 14);
    let z = Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        (-0.4 * (x[i] * x[i] + y[j] * y[j])).exp()
    });

    let surface = GridCubicSmoothingSpline::new([&x, &y], &z)
        .with_smooth(0.85)
        .fit()?;

    let xi = Array1::linspace(-2.0_f64, 2.0, 40);
    let yi = Array1::linspace(-2.0_f64, 2.0, 40);
    let zi = surface.eval_2d(&xi, &yi)?;
    let dz_dx = surface.differentiate_axis(Axis(0))?.eval_point(0.5, -0.5)?;
    println!("Grid shape: {:?}, ∂S/∂x(0.5, -0.5) = {dz_dx:.4}", zi.shape());
    Ok(())
}
```

## Examples

Interactive and static plotting examples live in the dedicated `spline-approx-examples` workspace
crate (`examples/`, powered by [`cartesius`](https://crates.io/crates/cartesius)), keeping the core
`spline-approx` library free of GUI/plotting dependencies.

| Example | Description | Command |
| :--- | :--- | :--- |
| `smoothing_comparison` | 2×2 grid comparing `smooth = 0.0` (linear regression), automatic `csaps` heuristic, `0.50`, and `1.0` (interpolation) | `cargo run -p spline-approx-examples --bin smoothing_comparison` |
| `weighted_and_outliers` | Unweighted vs. inverse-variance weighted (`w = 1/σ²`) fit with `±σ` error bars and pointwise residuals | `cargo run -p spline-approx-examples --bin weighted_and_outliers` |
| `derivatives` | Exact `S(x)`, `S'(x)`, and `S''(x)` compared against analytical derivatives (showing natural BCs `S'' = 0`) | `cargo run -p spline-approx-examples --bin derivatives` |
| `multidim_curves` | Simultaneous 3-channel fitting and 2-D parametric trajectory `(x(t), y(t))` along `Axis(0)` | `cargo run -p spline-approx-examples --bin multidim_curves` |
| `grid_surface_3d` | 2×2 rotatable 3-D surface comparison (`Surface3D` + `Series3D`) for `GridCubicSmoothingSpline` and `∂S/∂x` | `cargo run -p spline-approx-examples --bin grid_surface_3d` |
| `interactive_smoothing` | Interactive slider (`smooth` in `[0, 1]`) updating `S(x)` and `S'(x)` in real time | `cargo run -p spline-approx-examples --bin interactive_smoothing` |

## References

- Carl de Boor, *A Practical Guide to Splines*, Springer (smoothing spline formulation `SMOOTH`).
- `csaps` (Cubic Spline Approximation) trace-ratio smoothing heuristic.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.
