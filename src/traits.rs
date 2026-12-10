//! Numeric trait definitions for real-valued spline computations.

use ndarray::NdFloat;
use num_traits::{Float, MulAdd};

mod private {
    /// Sealing trait to restrict `Real` implementations to supported floating-point types.
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Trait capturing the floating-point capabilities required for spline fitting and evaluation.
///
/// This trait is sealed and implemented exclusively for [`f32`] and [`f64`].
pub trait Real: NdFloat + Float + MulAdd<Output = Self> + private::Sealed {
    /// Constant value `2.0`.
    const TWO: Self;
    /// Constant value `3.0`.
    const THREE: Self;
    /// Constant value `4.0`.
    const FOUR: Self;
    /// Constant value `6.0`.
    const SIX: Self;

    /// Converts a `usize` count or polynomial degree to `Self` without panicking.
    fn from_usize(n: usize) -> Self;
}

impl Real for f32 {
    const TWO: Self = 2.0;
    const THREE: Self = 3.0;
    const FOUR: Self = 4.0;
    const SIX: Self = 6.0;

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn from_usize(n: usize) -> Self {
        n as Self
    }
}

impl Real for f64 {
    const TWO: Self = 2.0;
    const THREE: Self = 3.0;
    const FOUR: Self = 4.0;
    const SIX: Self = 6.0;

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn from_usize(n: usize) -> Self {
        n as Self
    }
}
