"""Band-limited gradient fusion: repair only the seam, never shift the interior.

GradientFusion solves Poisson over the whole operation domain, so any mismatch
between the before image just outside the domain and the proposal (an old cast
shadow, a halo of the removed item, an exposure change) is spread as a smooth
offset across the entire interior. On exposure-aligned real pairs this offset
was 5-13 RGB levels with a correct (oracle) proposal.

Here Poisson is solved only in an inner band of the domain. Its Dirichlet
boundary is the before image on the outside and the untouched proposal on the
inside, so the interior equals the proposal exactly and all correction stays in
the band. Guidance gradients come from the proposal.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .gradient_fusion import GradientFusion


class BandFusion:
    """Factor the fixed band once when comparing many proposals of one scene."""

    def __init__(self, operation, removed, width):
        operation = np.asarray(operation, bool)
        band = operation & (distance_transform_edt(operation) <= width)
        self.inner = operation & ~band
        self.solver = GradientFusion(band, removed, collar=width)

    def __call__(self, before, proposal):
        base = before.copy()
        base[self.inner] = proposal[self.inner]
        # The core is a real proposal boundary, not an exterior seam to extrapolate.
        return self.solver(base, proposal, 'vanilla', boundary_keep=self.inner)


def band_fusion(before, proposal, operation, removed, width):
    return BandFusion(operation, removed, width)(before, proposal)
