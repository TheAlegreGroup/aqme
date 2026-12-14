"""Restricted-step partitioned rational-function optimization.

Adapted from FAMEX 0.5.0 famex/optimizers/ts_step.py to retain the
CMIN TBLITE transition-state algorithm without importing FAMEX.
The restricted-step P-RFO mathematics is also checked against FAMEX 0.6.0.
https://github.com/rlaplaza-lab/famex

MIT License

Copyright (c) 2025 rlaplaza-lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh as scipy_eigh

NULL_MODE_THRESHOLD = 1e-3

def symmetrize_hessian(hessian):
    return np.asarray(0.5 * (hessian + hessian.T), dtype=np.float64)

@dataclass
class TSStepResult:
    """Result of a single TS optimization step."""

    step: np.ndarray
    predicted_energy_change: float
    transition_mode: np.ndarray
    alpha: float = 1.0



def select_transition_mode(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    previous_mode: np.ndarray | None,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> tuple[int, np.ndarray, float]:
    """Select the transition mode with optional mode-following."""
    if previous_mode is None:
        vibrational = np.abs(eigenvalues) > null_threshold
        if np.any(vibrational):
            masked = np.where(vibrational, eigenvalues, np.inf)
            tv_index = int(np.argmin(masked))
        else:
            msg = (
                "Cannot determine transition mode: no vibrational eigenvalues "
                f"above null threshold ({null_threshold} eV/Å²)"
            )
            raise RuntimeError(msg)
    else:
        overlaps = np.abs(eigenvectors.T @ previous_mode)
        tv_index = int(np.argmax(overlaps))

    mode = eigenvectors[:, tv_index].copy()
    norm = np.linalg.norm(mode)
    if norm < 1e-12:
        msg = "Cannot determine transition mode: zero eigenvector"
        raise RuntimeError(msg)
    mode /= norm
    return tv_index, mode, float(eigenvalues[tv_index])



def _solve_restricted_rfo_2x2(
    gradient_proj: float, omega: float, alpha: float, maximize: bool
) -> float:
    """Step component from the 2×2 RFO problem with metric scale ``alpha``."""
    rfo = np.array([[0.0, gradient_proj], [gradient_proj, omega]])
    metric = np.array([[1.0, 0.0], [0.0, alpha]])
    eigvals, eigvecs = scipy_eigh(rfo, metric)
    idx = int(np.argmax(eigvals) if maximize else np.argmin(eigvals))
    lam = float(eigvals[idx])
    v = eigvecs[:, idx]
    if abs(v[0]) > 1e-12:
        return float(v[1] / v[0])
    denom = omega - alpha * lam
    if abs(denom) <= 1e-12:
        return 0.0
    return float(-gradient_proj / denom)



def _restricted_subspace_lambda(
    eigenvalues: np.ndarray,
    gradient_eigen: np.ndarray,
    tv_index: int,
    alpha: float,
) -> float:
    """Lowest eigenvalue of the scaled augmented Hessian.

    ``alpha`` scales the geometry block. The minimization step is
    ``-g / (ω − α λ)``.
    """
    mask = np.ones(len(eigenvalues), dtype=bool)
    mask[tv_index] = False
    omega_ot = eigenvalues[mask]
    g_ot = gradient_eigen[mask]
    n_ot = len(omega_ot)
    if n_ot == 0:
        return 0.0

    aug = np.zeros((n_ot + 1, n_ot + 1))
    aug[:n_ot, :n_ot] = np.diag(omega_ot)
    aug[:n_ot, n_ot] = g_ot
    aug[n_ot, :n_ot] = g_ot
    metric = np.eye(n_ot + 1) * alpha
    metric[n_ot, n_ot] = 1.0
    eigvals = scipy_eigh(aug, metric, eigvals_only=True)
    return float(np.min(eigvals))



def _restricted_prfo_step(
    gradient: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    alpha: float,
) -> np.ndarray:
    """RS-P-RFO step. Smaller ``alpha`` lengthens the step."""
    n = len(gradient)
    gradient_eigen = eigenvectors.T @ gradient
    y_eigen = np.zeros(n)
    y_eigen[tv_index] = _solve_restricted_rfo_2x2(
        float(gradient_eigen[tv_index]),
        float(eigenvalues[tv_index]),
        alpha,
        maximize=True,
    )
    lambda_ot = _restricted_subspace_lambda(eigenvalues, gradient_eigen, tv_index, alpha)
    for k in range(n):
        if k == tv_index:
            continue
        denom = eigenvalues[k] - alpha * lambda_ot
        y_eigen[k] = -gradient_eigen[k] / denom if abs(denom) > 1e-12 else 0.0
    return eigenvectors @ y_eigen



def _alpha_for_trust_radius(
    gradient: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    trust_radius: float,
    alpha: float,
    max_iter: int,
) -> float:
    """Find ``alpha`` whose RS-P-RFO step lies near the trust radius."""
    alpha_min = 1e-4
    alpha_max = 1e4
    alpha = float(np.clip(alpha, alpha_min, alpha_max))
    tolerance = 0.05 * trust_radius

    for _ in range(max_iter):
        step = _restricted_prfo_step(gradient, eigenvalues, eigenvectors, tv_index, alpha)
        step_norm = float(np.linalg.norm(step))
        if abs(step_norm - trust_radius) < tolerance:
            break
        if step_norm > trust_radius:
            alpha_min = alpha
            alpha = (alpha + alpha_max) / 2.0 if alpha_max < 1e4 else alpha * 1.5
        else:
            alpha_max = alpha
            alpha = (alpha_min + alpha) / 2.0 if alpha_min > 1e-4 else alpha * 0.8
        alpha = float(np.clip(alpha, alpha_min, alpha_max))
        if alpha_min >= alpha_max - 1e-10:
            break
    return alpha



def compute_restricted_prfo_step(
    gradient: np.ndarray,
    hessian: np.ndarray,
    trust_radius: float,
    previous_mode: np.ndarray | None = None,
    alpha: float = 1.0,
    max_alpha_iter: int = 20,
) -> TSStepResult:
    """RS-P-RFO step whose length matches ``trust_radius``.

    Plain Baker P-RFO (``alpha`` = 1) leaves stiff modes almost unmoved when the
    gradient is large. The metric scale is chosen so the step reaches the trust
    sphere, then capped if the search still overshoots.
    """
    sym_hessian = symmetrize_hessian(hessian)
    eigenvalues, eigenvectors = np.linalg.eigh(sym_hessian)
    tv_index, transition_mode, _omega_tv = select_transition_mode(
        eigenvalues,
        eigenvectors,
        previous_mode,
    )
    alpha_opt = _alpha_for_trust_radius(
        gradient=gradient,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        tv_index=tv_index,
        trust_radius=trust_radius,
        alpha=alpha,
        max_iter=max_alpha_iter,
    )
    step = _restricted_prfo_step(gradient, eigenvalues, eigenvectors, tv_index, alpha_opt)
    step_norm = float(np.linalg.norm(step))
    if step_norm > 1e-12 and step_norm > trust_radius:
        step = step / step_norm * trust_radius
    predicted = _predict_energy_change(step, gradient, sym_hessian)
    return TSStepResult(
        step=step,
        predicted_energy_change=predicted,
        transition_mode=transition_mode,
        alpha=alpha_opt,
    )



def _predict_energy_change(step: np.ndarray, gradient: np.ndarray, hessian: np.ndarray) -> float:
    """Quadratic model energy change: g^T s + 0.5 s^T H s."""
    return float(np.dot(step, gradient) + 0.5 * np.dot(step, hessian @ step))



def compute_step_quality(actual_energy_change: float, predicted_energy_change: float) -> float:
    """TS step quality factor Q in [-inf, 1]."""
    if abs(predicted_energy_change) < 1e-12:
        if abs(actual_energy_change) < 1e-12:
            return 1.0
        return -abs(actual_energy_change)
    ratio = actual_energy_change / predicted_energy_change
    return float(1.0 - abs(ratio - 1.0))



def adjust_trust_radius(
    trust_radius: float,
    step_quality: float,
    step_size: float,
    min_trust_radius: float,
    max_trust_radius: float,
) -> float:
    """Update trust radius from step quality (geomeTRIC-style)."""
    if step_quality >= 0.75:
        return float(min(trust_radius * np.sqrt(2.0), max_trust_radius))
    if step_quality >= 0.50:
        return trust_radius
    new_trust = 0.5 * min(trust_radius, step_size)
    return max(new_trust, min_trust_radius)

