"""Explicit flow-noise starts, dose-matched projection, and source-area compositing."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def projection_weights(mode: str, steps: int = 40) -> np.ndarray:
    if steps != 40:
        raise ValueError('The A0/A1 protocol fixes 40 updates.')
    weights = np.zeros(steps, dtype=np.float32)
    pulse = .35 * (1 - np.arange(16, dtype=np.float32) / 16) ** 2
    if mode == 'early':
        weights[:16] = pulse
    elif mode == 'late':
        weights[22:38] = pulse
    elif mode != 'none':
        raise ValueError(mode)
    return weights


def flow_state(prior, noise, sigma: float):
    if not 0 <= sigma <= 1:
        raise ValueError('sigma is an actual flow noise level in [0, 1]')
    return (1 - sigma) * prior + sigma * noise


def explicit_scheduler(scheduler_class, original_config, sequence_length: int,
                       sigma_start: float, device='cpu', steps: int = 40):
    """Preserve the default curve density, but supply *actual* scaled sigmas.

    The deployed scheduler applies both a dynamic shift and terminal stretching.
    Applying those again to a low-sigma warm start silently changes its meaning.
    Compute the full-noise curve once, scale its actual sigmas, then disable only
    those coordinate transforms in the scheduler consuming the explicit curve.
    Euler integration is unchanged; callers may choose an update budget.
    Existing paired-photo protocols retain the default 40 updates.
    """
    if not 0 < sigma_start <= 1:
        raise ValueError('A denoising run requires 0 < sigma_start <= 1')
    if steps < 2:raise ValueError('At least two denoising updates are required')
    config = dict(original_config)
    slope = (config['max_shift'] - config['base_shift']) / (
        config['max_image_seq_len'] - config['base_image_seq_len'])
    mu = config['base_shift'] + slope * (sequence_length - config['base_image_seq_len'])
    base = scheduler_class.from_config(config)
    base.set_timesteps(sigmas=np.linspace(1, 1 / steps, steps), mu=mu, device=device)
    full = base.sigmas.detach().cpu().float().numpy()
    requested = full[:-1].astype(np.float64) * sigma_start / float(full[0])
    exact = scheduler_class.from_config(config, use_dynamic_shifting=False,
                                        shift=1., shift_terminal=None)
    exact.set_timesteps(sigmas=requested.tolist(), mu=mu, device=device)
    actual = exact.sigmas.detach().cpu().float().numpy()
    np.testing.assert_allclose(actual[:-1], requested, rtol=2e-6, atol=1e-7)
    assert len(actual) == steps+1 and actual[-1] == 0 and np.all(np.diff(actual) < 0)
    return exact, requested.tolist(), {
        'sigma_start_requested': sigma_start, 'actual_sigmas': actual.tolist(),
        'canonical_full_noise_sigmas': full.tolist(), 'mu': float(mu),
        'updates': steps, 'dynamic_shift_applied_once': True,
        'explicit_consumer_config': dict(exact.config),
    }


def paired_canvas(before: np.ndarray, after: np.ndarray, operation: np.ndarray):
    if before.shape != after.shape or before.shape[:2] != operation.shape:
        raise ValueError('Use registered photographs and a matching operation mask.')
    if not operation.any():
        raise ValueError('Empty operation mask.')
    canvas = before.copy()
    canvas[operation] = after[operation]
    return canvas


def seam_perturbation(canvas: np.ndarray, operation: np.ndarray):
    """A2: fixed 10% linear-light gain in the inner 4/640-width boundary band."""
    width = max(1., 4 * max(operation.shape) / 640)
    band = operation & (distance_transform_edt(operation) <= width)
    rgb = canvas.astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    linear[band] = np.minimum(linear[band] * 1.10, 1.)
    rgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    result = canvas.copy()
    result[band] = np.rint(np.clip(rgb[band], 0, 1) * 255).astype(np.uint8)
    return result, band


def accept_generated(before: np.ndarray, generated: np.ndarray, operation: np.ndarray):
    """No target/canvas argument: never paste oracle interior back after inference."""
    width = max(1., 3 * max(operation.shape) / 640)
    alpha = np.clip(distance_transform_edt(operation) / width, 0, 1)
    result = np.rint(before * (1 - alpha[..., None]) + generated * alpha[..., None])
    result = np.clip(result, 0, 255).astype(np.uint8)
    result[~operation] = before[~operation]
    return result, alpha
