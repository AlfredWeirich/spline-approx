# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.1] - 2026-12-16

### Added
- `CubicSmoothingSpline::with_sorting()`: accepts unsorted data sites and merges duplicated sites (exactly equal `x`) into one sample with the weight-weighted mean `y` and the summed weight; equivalent to keeping every duplicate for the least-squares objective. `NaN`/`±Inf` sites, mismatched lengths, invalid weights and unrepresentable spacing are still rejected, and fewer than two distinct sites yield `SplineError::TooFewPoints`.
- `NdSpline::differentiate_n(n)` for derivatives of arbitrary order (`n >= order` yields the zero spline of order 1; large `n` is cheap).
- `NdSpline::antiderivative()` returning the indefinite integral `F` (`F' = S`, `F(breaks[0]) = 0`, continuous at all knots, order + 1).
- `NdSpline::integrate(a, b)` (per output dimension) and `NdSpline::integrate_1d(a, b)` for definite integrals, including reversed bounds and extrapolation with the boundary pieces.
- New example `sorting_and_integration`: unsorted sensor log with duplicate timestamps → `with_sorting()` fit, acceleration/jerk via `differentiate_n`, distance via `antiderivative`, and per-interval `integrate_1d` compared against the analytical solution.
- Crate and README documentation of the lenient vs. strict evaluation semantics (see below).

### Changed
- Documented (instead of changed) the `NaN` handling: `NdSpline::approximate` is lenient and infallible (empty `xi` → shape `(ndim, 0)`, `NaN` propagates, `±Inf` is evaluated), while `NdSpline::try_approximate`/`eval_1d`, `CubicSmoothingSpline::approximate`/`eval_1d` and the `GridSpline` evaluators are strict and return `SplineError::EmptyEvaluationSites` / `SplineError::NonFiniteInput`. No behaviour changed, so existing code keeps working.
- Minimum supported Rust version raised to 1.88 (CI MSRV job and `rust-version` updated).

## [0.4.0] - 2026-12-15

### Added
- `GridCubicSmoothingSpline` and `GridSpline<T, D>` (`src/grid.rs`) for tensor-product natural cubic smoothing splines on 2-D surfaces and N-D rectilinear grids, including per-axis smoothing/weights, `eval_2d()`, zero-allocation `eval_point()`, and exact partial derivatives via `differentiate_axis()`.
- `CubicSmoothingSpline::fit()` returning `Result<NdSpline<T>>` directly without an intermediate `Option`.
- `NdSpline::eval_1d()` and `CubicSmoothingSpline::eval_1d()` returning a flat `Result<Array1<T>>` for 1-D splines without `.row(0)` indexing.
- `NdSpline::try_approximate()` for validated multi-dimensional evaluation (`Result<Array2<T>>`).
- Fallible builder accessors `try_spline()`, `try_into_spline()`, and `try_smooth()` returning `Result<_, SplineError>` (`SplineError::NotBuilt`).
- `SplineError::NotOneDimensional` and `SplineError::EmptyData` error variants.
- Dedicated `spline-approx-examples` workspace crate (`examples/`, `publish = false`) with six interactive and static plotting examples powered by `cartesius`:
  - `smoothing_comparison`: 2×2 comparison across `smooth = 0.0`, automatic `csaps`, `0.50`, and `1.0`
  - `weighted_and_outliers`: inverse-variance weighted smoothing (`w = 1/σ²`) with `±σ` error bars and residuals
  - `derivatives`: exact `S(x)`, `S'(x)`, and `S''(x)` against analytical references
  - `multidim_curves`: simultaneous 3-channel fitting and 2-D parametric trajectory `(x(t), y(t))` along `Axis(0)`
  - `grid_surface_3d`: rotatable 2×2 3-D surface comparison (`Surface3D` + `Series3D`) for `GridCubicSmoothingSpline` and partial derivative `∂S/∂x`
  - `interactive_smoothing`: live `smooth` slider updating `S(x)` and `S'(x)` in real time
- `LICENSE-APACHE` and `LICENSE-MIT` license files in the repository root.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) checking formatting, `clippy`, workspace tests, and MSRV 1.85 for the core library.
- `CHANGELOG.md` and README badges (crates.io, docs.rs, CI, license).

### Changed
- **Breaking:** `NdSpline::new()` now returns `Result<Self, SplineError>` instead of panicking on invalid inputs, eliminating all panics/unwraps across the crate and examples (`#![deny(clippy::unwrap_used, clippy::expect_used)]`).
- Converted the repository into a Cargo workspace so `spline-approx` has no dependency (not even dev-dependency) on `cartesius` or `iced`.

## [0.3.1] - 2026-12-11

### Changed
- Improved `README.md` documentation and added animated spline smoothing demo (`assets/SplineDemo.gif`).
- Excluded `assets/*` from published crates.io packages.

## [0.3.0] - 2026-12-10

### Added
- Dedicated `O(N)` symmetric pentadiagonal `L D L^T` solver (`linalg.rs`) removing external sparse-matrix dependencies.
- Owned, lifetime-free (`Send + Sync + 'static`) `NdSpline<T>` representation with `try_new`, `differentiate`, and monotonicity-hinted Horner evaluation.
- Direct `O(N)` weighted linear least-squares regression for `smooth = 0.0`.
- Structured `SplineError` (`CsapsError` alias) validation and error reporting.
- Modular crate structure (`error`, `linalg`, `smoothing`, `spline`, `traits`) and comprehensive unit/doc test suite.

### Changed
- Upgraded `ndarray` to `0.17` and set MSRV to Rust `1.85` (Edition 2024).

## [0.2.2] - 2026-12-10

### Changed
- Updated crate metadata, keywords, and categories for crates.io.

## [0.2.1] - 2026-12-10

### Changed
- Initial crate polish and documentation cleanup.

## [0.2.0] - 2026-12-10

### Added
- Initial release of `spline-approx` on crates.io.
