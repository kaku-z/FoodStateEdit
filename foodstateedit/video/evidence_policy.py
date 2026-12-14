"""Evidence policy on image or pooled grids; no sampler, VAE or torch dependency."""


def reference_strength(observed_mean, inferred_mean, inferred_any,
                       tool_any, food_any, *, use_surface_evidence=True,
                       inferred_strength=.35, metal_strength=.10):
    """Works on numpy arrays or torch tensors, before backend-specific packing.

    Inputs describe target-visible surfaces, not source-image occluded pixels.
    Confidence is a design prior, not a measured probability of correctness.
    Mixed food/tool cells retain food evidence. Adapters own spatial/temporal
    pooling and the conversion from confidence to their actual conditioning API.
    """
    strength = observed_mean * 0 + 1
    released = tool_any & ~food_any
    strength[released] = metal_strength
    if use_surface_evidence:
        surface = inferred_strength + (1 - inferred_strength) * (
            observed_mean / (observed_mean + inferred_mean + 1e-8))
        strength[inferred_any] = surface[inferred_any]
    return strength, released
