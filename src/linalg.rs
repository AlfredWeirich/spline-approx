//! Native linear algebra routines for symmetric pentadiagonal smoothing spline systems.
//!
//! Because the cubic smoothing spline normal equations `A * u = b` with
//! `A = 6 * (1 - p) * Q^T * W^{-1} * Q + p * R` are always symmetric positive-definite
//! and pentadiagonal (half-bandwidth `2`), this module solves the system directly in
//! `O(n)` time and `O(n)` memory without general sparse matrix factorization overhead.

use ndarray::{Array2, ArrayView1, Axis};

use crate::error::{Result, SplineError};
use crate::traits::Real;

/// In-place `L D L^T` factorization of a symmetric positive-definite pentadiagonal matrix.
///
/// The factor `L` is unit lower-triangular with at most two subdiagonals (`l1` and `l2`),
/// and `D` is strictly positive diagonal (`diag`).
#[derive(Debug, Clone)]
pub(crate) struct PentadiagonalLdlt<T: Real> {
    diag: Vec<T>,
    l1: Vec<T>,
    l2: Vec<T>,
}

impl<T: Real> PentadiagonalLdlt<T> {
    /// Computes the `L D L^T` factorization of a symmetric pentadiagonal matrix.
    ///
    /// # Arguments
    /// - `diag`: main diagonal entries `A[i, i]` of length `m >= 1`.
    /// - `sub1`: first subdiagonal entries `A[i + 1, i]` of length `m.saturating_sub(1)`.
    /// - `sub2`: second subdiagonal entries `A[i + 2, i]` of length `m.saturating_sub(2)`.
    ///
    /// # Errors
    /// Returns [`SplineError::SolverFailed`] if the band lengths are inconsistent or if any
    /// pivot `D[i]` is non-positive or non-finite.
    pub(crate) fn factorize(diag: &[T], sub1: &[T], sub2: &[T]) -> Result<Self> {
        let m = diag.len();
        if m == 0 {
            return Err(SplineError::SolverFailed(
                "cannot factorize an empty linear system".to_string(),
            ));
        }
        if sub1.len() != m.saturating_sub(1) || sub2.len() != m.saturating_sub(2) {
            return Err(SplineError::SolverFailed(
                "inconsistent pentadiagonal band lengths".to_string(),
            ));
        }

        let mut d = vec![T::zero(); m];
        let mut l1 = vec![T::zero(); m.saturating_sub(1)];
        let mut l2 = vec![T::zero(); m.saturating_sub(2)];

        for i in 0..m {
            let mut d_i = diag[i];
            if i >= 1 {
                d_i -= l1[i - 1] * l1[i - 1] * d[i - 1];
            }
            if i >= 2 {
                d_i -= l2[i - 2] * l2[i - 2] * d[i - 2];
            }

            if !(d_i > T::zero() && d_i.is_finite()) {
                return Err(SplineError::SolverFailed(format!(
                    "non-positive or non-finite LDLT pivot at index {i}"
                )));
            }
            d[i] = d_i;

            if i + 1 < m {
                let mut s1 = sub1[i];
                if i >= 1 {
                    s1 -= l2[i - 1] * l1[i - 1] * d[i - 1];
                }
                l1[i] = s1 / d_i;
            }

            if i + 2 < m {
                l2[i] = sub2[i] / d_i;
            }
        }

        Ok(Self { diag: d, l1, l2 })
    }

    /// Solves `A * x = rhs` in-place, overwriting `rhs` with the solution `x`.
    ///
    /// # Errors
    /// Returns [`SplineError::SolverFailed`] if `rhs.len()` does not match the factorized
    /// system size or if any computed solution entry is non-finite.
    pub(crate) fn solve_in_place(&self, rhs: &mut [T]) -> Result<()> {
        let m = self.diag.len();
        if rhs.len() != m {
            return Err(SplineError::SolverFailed(format!(
                "RHS length ({}) does not match system dimension ({m})",
                rhs.len()
            )));
        }

        // Forward substitution: L * z = rhs
        for i in 1..m {
            let mut sum = rhs[i] - self.l1[i - 1] * rhs[i - 1];
            if i >= 2 {
                sum -= self.l2[i - 2] * rhs[i - 2];
            }
            rhs[i] = sum;
        }

        // Diagonal scaling: D * y = z
        for i in 0..m {
            rhs[i] /= self.diag[i];
        }

        // Backward substitution: L^T * x = y
        for i in (0..m.saturating_sub(1)).rev() {
            let mut sum = rhs[i] - self.l1[i] * rhs[i + 1];
            if i + 2 < m {
                sum -= self.l2[i] * rhs[i + 2];
            }
            rhs[i] = sum;
        }

        if !rhs.iter().all(|v| v.is_finite()) {
            return Err(SplineError::SolverFailed(
                "non-finite value produced by pentadiagonal LDLT solve".to_string(),
            ));
        }

        Ok(())
    }

    /// Solves `A * X = B` for a dense matrix `B` whose columns are independent RHS vectors.
    ///
    /// Reuses a single scratch buffer across all columns to avoid per-dimension allocations.
    ///
    /// # Errors
    /// Returns [`SplineError::SolverFailed`] if dimensions do not match or the solve produces
    /// non-finite values.
    pub(crate) fn solve_matrix(&self, b: &Array2<T>) -> Result<Array2<T>> {
        let m = self.diag.len();
        if b.nrows() != m {
            return Err(SplineError::SolverFailed(format!(
                "RHS row count ({}) does not match system dimension ({m})",
                b.nrows()
            )));
        }

        let mut x = Array2::<T>::zeros(b.raw_dim());
        let mut scratch = vec![T::zero(); m];

        for (b_col, mut x_col) in b.axis_iter(Axis(1)).zip(x.axis_iter_mut(Axis(1))) {
            for (dst, &src) in scratch.iter_mut().zip(b_col.iter()) {
                *dst = src;
            }
            self.solve_in_place(&mut scratch)?;
            for (dst, &src) in x_col.iter_mut().zip(scratch.iter()) {
                *dst = src;
            }
        }

        Ok(x)
    }
}

/// Assembled symmetric pentadiagonal smoothing system bands and resolved smoothing parameter.
pub(crate) struct SmoothingSystem<T> {
    pub(crate) diag: Vec<T>,
    pub(crate) sub1: Vec<T>,
    pub(crate) sub2: Vec<T>,
    pub(crate) smooth: T,
}

/// Assembles the three symmetric bands `(diag, sub1, sub2)` of the smoothing spline system
/// `A = 6 * (1 - p) * Q^T * W^{-1} * Q + p * R` and resolves `smooth` if omitted.
///
/// # Arguments
/// - `dx`: step widths `x[k + 1] - x[k]` of length `N - 1` (`N >= 3`).
/// - `weights`: optional strictly positive weights `w[k]` of length `N`.
/// - `smooth`: optional smoothing parameter `p` in `(0, 1]`.
///
/// # Returns
/// A [`SmoothingSystem`] ready for [`PentadiagonalLdlt::factorize`].
///
/// # Errors
/// Returns [`SplineError::SolverFailed`] if automatic smoothing estimation encounters
/// non-positive or non-finite traces.
pub(crate) fn build_smoothing_bands<T: Real>(
    dx: ArrayView1<'_, T>,
    weights: Option<ArrayView1<'_, T>>,
    smooth: Option<T>,
) -> Result<SmoothingSystem<T>> {
    let pieces = dx.len();
    if pieces < 2 {
        return Err(SplineError::TooFewPoints {
            actual: pieces + 1,
            minimum: 3,
        });
    }
    if let Some(w) = weights {
        if w.len() != pieces + 1 {
            return Err(SplineError::DimensionMismatch {
                expected: pieces + 1,
                actual: w.len(),
                context: "weights vs x",
            });
        }
    }
    let m = pieces - 1; // number of interior knots: N - 2 >= 1

    let odx: Vec<T> = dx.iter().map(|&h| T::one() / h).collect();
    let inv_w = |idx: usize| -> T {
        match weights {
            Some(w) => T::one() / w[idx],
            None => T::one(),
        }
    };

    let mut b_diag = Vec::with_capacity(m);
    let mut b_sub1 = Vec::with_capacity(m.saturating_sub(1));
    let mut b_sub2 = Vec::with_capacity(m.saturating_sub(2));

    let mut r_diag = Vec::with_capacity(m);
    let mut r_sub1 = Vec::with_capacity(m.saturating_sub(1));

    let mut trace_b = T::zero();
    let mut trace_r = T::zero();

    for i in 0..m {
        let r0 = odx[i];
        let r1 = odx[i + 1];
        let r01 = r0 + r1;

        let bd = r0 * r0 * inv_w(i) + r01 * r01 * inv_w(i + 1) + r1 * r1 * inv_w(i + 2);
        let rd = T::TWO * (dx[i] + dx[i + 1]);

        b_diag.push(bd);
        r_diag.push(rd);
        trace_b += bd;
        trace_r += rd;

        if i + 1 < m {
            let r2 = odx[i + 2];
            let r12 = r1 + r2;
            let bs1 = -r1 * (r01 * inv_w(i + 1) + r12 * inv_w(i + 2));
            b_sub1.push(bs1);
            r_sub1.push(dx[i + 1]);
        }

        if i + 2 < m {
            let r2 = odx[i + 2];
            b_sub2.push(r1 * r2 * inv_w(i + 2));
        }
    }

    let resolved_smooth = if let Some(s) = smooth {
        s
    } else {
        if !(trace_b > T::zero() && trace_b.is_finite() && trace_r.is_finite()) {
            return Err(SplineError::SolverFailed(
                "unable to determine automatic smoothing parameter from data".to_string(),
            ));
        }
        T::one() / (T::one() + trace_r / (T::SIX * trace_b))
    };

    let s1 = T::SIX * (T::one() - resolved_smooth);

    let diag: Vec<T> = b_diag
        .into_iter()
        .zip(r_diag)
        .map(|(b, r)| s1 * b + resolved_smooth * r)
        .collect();
    let sub1: Vec<T> = b_sub1
        .into_iter()
        .zip(r_sub1)
        .map(|(b, r)| s1 * b + resolved_smooth * r)
        .collect();
    let sub2: Vec<T> = b_sub2.into_iter().map(|b| s1 * b).collect();

    Ok(SmoothingSystem {
        diag,
        sub1,
        sub2,
        smooth: resolved_smooth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matvec_pentadiagonal(diag: &[f64], sub1: &[f64], sub2: &[f64], x: &[f64]) -> Vec<f64> {
        let m = diag.len();
        let mut y = vec![0.0; m];
        for i in 0..m {
            let mut acc = diag[i] * x[i];
            if i >= 1 {
                acc += sub1[i - 1] * x[i - 1];
            }
            if i + 1 < m {
                acc += sub1[i] * x[i + 1];
            }
            if i >= 2 {
                acc += sub2[i - 2] * x[i - 2];
            }
            if i + 2 < m {
                acc += sub2[i] * x[i + 2];
            }
            y[i] = acc;
        }
        y
    }

    #[test]
    fn test_pentadiagonal_ldlt_residual_across_sizes() -> Result<()> {
        for m in [1usize, 2, 3, 5, 50] {
            let diag: Vec<f64> = (0..m).map(|i| 10.0 + (i % 4) as f64).collect();
            let sub1: Vec<f64> = (0..m.saturating_sub(1))
                .map(|i| -2.0 + 0.1 * (i % 3) as f64)
                .collect();
            let sub2: Vec<f64> = (0..m.saturating_sub(2))
                .map(|i| 0.5 + 0.05 * (i % 2) as f64)
                .collect();

            let rhs_orig: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.7).sin() + 1.0).collect();
            let mut x = rhs_orig.clone();

            let ldlt = PentadiagonalLdlt::factorize(&diag, &sub1, &sub2)?;
            ldlt.solve_in_place(&mut x)?;

            let ax = matvec_pentadiagonal(&diag, &sub1, &sub2, &x);
            let max_res = ax
                .iter()
                .zip(&rhs_orig)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            assert!(
                max_res < 1e-12,
                "residual too large for m={m}: max_res={max_res}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_pentadiagonal_ldlt_rejects_non_spd() {
        let diag = [1.0_f64, 1.0];
        let sub1 = [2.0_f64]; // determinant = 1 - 4 = -3 < 0
        let sub2: [f64; 0] = [];
        assert!(matches!(
            PentadiagonalLdlt::factorize(&diag, &sub1, &sub2),
            Err(SplineError::SolverFailed(_))
        ));
    }
}
