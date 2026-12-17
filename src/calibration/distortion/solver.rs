//! Huber IRLS and Cholesky SPD linear solvers for distortion model fitting.

use super::DistortionError;

// ---------- Huber IRLS & Cholesky SPD linear solvers ----------

fn solve_huber_irls(
    n: usize,
    step_tol: f64,
    mut assemble: impl FnMut(usize, &[f64], &mut [f64], &mut [f64]),
) -> Result<Vec<f64>, DistortionError> {
    let mut x = vec![0.0_f64; n];
    let mut h = vec![0.0_f64; n * n];
    let mut g = vec![0.0_f64; n];

    for iter in 0..10 {
        assemble(iter, &x, &mut h, &mut g);
        solve_spd(&mut h, &mut g, n)?;
        let step = g
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        x.copy_from_slice(&g);
        if iter >= 2 && step < step_tol {
            break;
        }
    }
    Ok(x)
}

#[inline]
fn huber_weight(iter: usize, y: f64, pred: f64, huber_c: f64) -> f64 {
    if iter == 0 {
        1.0
    } else {
        let r = (y - pred).abs();
        if r <= huber_c { 1.0 } else { huber_c / r }
    }
}

pub(super) fn solve_huber_irls_dense(
    rows: &[Vec<f64>],
    rhs: &[f64],
    diag_reg: &[f64],
    extra_penalty: Option<&[f64]>,
    huber_c: f64,
) -> Result<Vec<f64>, DistortionError> {
    let n = diag_reg.len();
    solve_huber_irls(n, 1e-8, |iter, x, h, g| {
        if let Some(p) = extra_penalty {
            h.copy_from_slice(p);
        } else {
            h.fill(0.0);
        }
        g.fill(0.0);
        for i in 0..n {
            h[i * n + i] += diag_reg[i];
        }
        for (row, &y) in rows.iter().zip(rhs.iter()) {
            let pred: f64 = if iter == 0 {
                0.0
            } else {
                row.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
            };
            let w = huber_weight(iter, y, pred, huber_c);
            for i in 0..n {
                let wi = w * row[i];
                g[i] += wi * y;
                let row_off = i * n;
                for j in 0..=i {
                    h[row_off + j] += wi * row[j];
                }
            }
        }
    })
}

pub(super) fn solve_huber_irls_sparse(
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
    n: usize,
    penalty: &[f64],
    huber_c: f64,
) -> Result<Vec<f64>, DistortionError> {
    solve_huber_irls(n, 1e-7, |iter, x, h, g| {
        h.copy_from_slice(penalty);
        g.fill(0.0);
        for (row, &y) in rows.iter().zip(rhs.iter()) {
            let pred: f64 = if iter == 0 {
                0.0
            } else {
                row.iter().map(|&(idx, a)| a * x[idx]).sum()
            };
            let w = huber_weight(iter, y, pred, huber_c);
            for &(i, ai) in row {
                let wi = w * ai;
                g[i] += wi * y;
                let row_off = i * n;
                for &(j, aj) in row {
                    if j <= i {
                        h[row_off + j] += wi * aj;
                    }
                }
            }
        }
    })
}

/// In-place Cholesky decomposition `A = L Lᵀ` and solve `A x = b` (overwriting `b` with `x`).
pub(super) fn solve_spd(a: &mut [f64], b: &mut [f64], n: usize) -> Result<(), DistortionError> {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return Err(DistortionError::Singular(format!(
                        "normal matrix not positive definite at pivot {i} ({sum:.3e})"
                    )));
                }
                a[i * n + j] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
    }
    // Forward substitution: L y = b
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= a[i * n + k] * b[k];
        }
        b[i] = sum / a[i * n + i];
    }
    // Back substitution: Lᵀ x = y
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in (i + 1)..n {
            sum -= a[k * n + i] * b[k];
        }
        b[i] = sum / a[i * n + i];
    }
    Ok(())
}
