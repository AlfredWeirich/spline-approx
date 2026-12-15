//! Error types returned by spline construction, fitting, and evaluation.

use ndarray::ShapeError;
use thiserror::Error;

/// Convenience alias for fallible operations in this crate.
pub type Result<T> = std::result::Result<T, SplineError>;

/// Backwards-compatible alias for [`SplineError`].
///
/// Retained to ease migration from `v0.2.x` (`CsapsError`) to `v0.3.0`.
pub type CsapsError = SplineError;

/// Structured error type surfaced by [`NdSpline`](crate::NdSpline) and
/// [`CubicSmoothingSpline`](crate::CubicSmoothingSpline).
#[derive(Error, Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SplineError {
    /// Fewer data sites were provided than required to form at least one spline piece.
    #[error("too few data points: got {actual}, expected at least {minimum}")]
    TooFewPoints {
        /// Number of points provided.
        actual: usize,
        /// Minimum number of points required.
        minimum: usize,
    },

    /// One or more input values in the specified field were `NaN` or `±Inf`.
    #[error("non-finite value(s) detected in `{field}`")]
    NonFiniteInput {
        /// Name of the offending input parameter.
        field: &'static str,
    },

    /// Data sites or breakpoints are not strictly increasing (`x_0 < x_1 < ... < x_N`).
    #[error("data site values must be strictly increasing: x_0 < x_1 < ... < x_N")]
    NonMonotonicSites,

    /// Spacing between adjacent data sites is too small or too large to be safely represented.
    #[error("data site spacing is out of representable numerical range")]
    InvalidSiteSpacing,

    /// Sample array `y` has zero dimensionality (0-D scalar).
    #[error("`y` has zero dimensionality; expected at least 1 axis")]
    ZeroDimensionalData,

    /// An input array or coefficient matrix contains zero elements (e.g. a zero-length axis).
    #[error("input `{field}` must not be empty")]
    EmptyData {
        /// Name of the empty input parameter.
        field: &'static str,
    },

    /// A 1-D evaluation method (such as [`NdSpline::eval_1d`](crate::NdSpline::eval_1d)) was
    /// called on a spline whose output dimension `ndim` is not `1`.
    #[error("expected a 1-D spline (ndim == 1), but spline has ndim == {ndim}")]
    NotOneDimensional {
        /// Actual number of output dimensions of the spline.
        ndim: usize,
    },

    /// Specified sample `axis` exceeds the number of dimensions of `y`.
    #[error("axis {axis} is out of bounds for `y` with {ndim} dimensions")]
    AxisOutOfBounds {
        /// Requested axis index.
        axis: usize,
        /// Dimensionality of `y`.
        ndim: usize,
    },

    /// Two inputs have incompatible lengths or shapes.
    #[error("dimension mismatch for {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length provided.
        actual: usize,
        /// Description of the mismatched inputs.
        context: &'static str,
    },

    /// One or more pointwise weights are non-finite, zero, negative, or non-invertible.
    #[error("weights must be finite and strictly positive (> 0)")]
    InvalidWeight,

    /// Smoothing parameter lies outside `[0, 1]` or is non-finite.
    #[error("smoothing parameter must be finite and within [0, 1], got {value}")]
    InvalidSmooth {
        /// Formatted representation of the invalid smoothing value.
        value: String,
    },

    /// Coefficient matrix column count does not match a positive multiple of `pieces`.
    #[error("coefficient column count ({cols}) must be a positive multiple of pieces ({pieces})")]
    InvalidCoefficients {
        /// Number of columns in the coefficient matrix.
        cols: usize,
        /// Number of spline intervals (`breaks.len() - 1`).
        pieces: usize,
    },

    /// Evaluation was requested with an empty query vector `xi`.
    #[error("evaluation sites `xi` must contain at least 1 element")]
    EmptyEvaluationSites,

    /// A builder accessor or evaluation method was called before `build()` succeeded.
    #[error("spline has not been built yet; call `build()` or `fit()` first")]
    NotBuilt,

    /// Numerical failure in the linear system solver or regression fallback.
    #[error("linear system solver failed: {0}")]
    SolverFailed(String),

    /// Failed to reshape a 2-D intermediate evaluation array back to the original N-D shape.
    #[error(
        "cannot reshape 2-D array with shape {input_shape:?} to {}-D array with shape {output_shape:?} along axis {axis}: {source}",
        output_shape.len()
    )]
    ReshapeFrom2d {
        /// Shape of the 2-D intermediate array.
        input_shape: Vec<usize>,
        /// Target N-D shape before axis permutation.
        output_shape: Vec<usize>,
        /// Target sample axis.
        axis: usize,
        /// Underlying `ndarray` shape error.
        #[source]
        source: ShapeError,
    },

    /// Failed to reshape an N-D sample array into a 2-D `(features, samples)` matrix.
    #[error(
        "cannot reshape {}-D array with shape {input_shape:?} along axis {axis} to 2-D array with shape {output_shape:?}: {source}",
        input_shape.len()
    )]
    ReshapeTo2d {
        /// Original N-D input shape.
        input_shape: Vec<usize>,
        /// Target 2-D shape.
        output_shape: Vec<usize>,
        /// Sample axis being flattened to columns.
        axis: usize,
        /// Underlying `ndarray` shape error.
        #[source]
        source: ShapeError,
    },
}
