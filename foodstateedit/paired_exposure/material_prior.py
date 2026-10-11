"""Soft low-frequency latent guidance on inferred underlying-food support."""
import numpy as np


def material_callback(anchor, noise, support, grid_shape, amplitude=.5, early_steps=20):
    import torch
    import torch.nn.functional as F
    h, w = grid_shape
    weight = torch.from_numpy(np.asarray(support, dtype='float32'))[None, None].to(anchor.device)
    weight = F.interpolate(weight, size=(h, w), mode='area').flatten(2).transpose(1, 2)
    trace = []

    def callback(pipeline, index, timestep, values):
        latent = values['latents']
        sigma = float(pipeline.scheduler.sigmas[index+1])
        strength = amplitude*(1-index/early_steps)**2 if index < early_steps else 0.
        delta = ((1-sigma)*anchor+sigma*noise).float()-latent.float()
        grid = delta.transpose(1, 2).reshape(1, -1, h, w)
        smooth = F.avg_pool2d(grid, 3, stride=1, padding=1, count_include_pad=False)
        correction = strength*weight*smooth.flatten(2).transpose(1, 2)
        values['latents'] = (latent.float()+correction).to(latent.dtype)
        trace.append(dict(step=index, sigma_next=sigma, strength=strength,
                          correction_rms=float(correction.square().mean().sqrt())))
        return values

    return callback, trace
