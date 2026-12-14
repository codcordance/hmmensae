"""Fixed-size ancestor draws for both OVSMC updates, compatible with CUDA graphs."""

import torch

METHODS = ("systematic", "multinomial", "stratified", "residual")


def ancetres(log_poids, nombre, alea, method="systematic"):
    """Draw 'nombre' parents from N log weights. The proposal pass may use fewer than N."""
    weights_N = log_poids.softmax(dim=0)
    device = weights_N.device
    if method == "multinomial":
        points = torch.rand(nombre, device=device, generator=alea)
    elif method in ("systematic", "stratified"):
        # One shared offset for systematic resampling, one per stratum otherwise.
        shape = () if method == "systematic" else (nombre,)
        offsets = torch.rand(shape, device=device, generator=alea)
        points = (torch.arange(nombre, device=device) + offsets) / nombre
    elif method == "residual":
        # Allocate floor(K w_i) copies, then sample the remaining slots independently.
        # Keep a static shape even when the number of residual slots is zero.
        expected_N = nombre * weights_N
        copies_N = expected_N.floor()
        ends_N = copies_N.cumsum(0)
        slots = torch.arange(nombre, device=device, dtype=weights_N.dtype)
        fixed = torch.searchsorted(ends_N, slots, right=True)
        residual_N = (expected_N - copies_N).cumsum(0)
        u = torch.rand(nombre, device=device, generator=alea)
        extra = torch.searchsorted(residual_N, u * residual_N[-1], right=True)
        return torch.where(slots < ends_N[-1], fixed, extra).clamp_max(
            len(log_poids) - 1
        )
    else:
        raise ValueError(f"Unknown resampling method: {method}")
    return torch.searchsorted(weights_N.cumsum(0), points).clamp_max(len(log_poids) - 1)
