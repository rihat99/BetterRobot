"""The contract of a robust kernel, checked on one instance.

The check covers the shapes, `rho(0) = 0`, `rho` never decreasing, and `weight` equal
to twice the derivative of `rho`, the factor the solvers assume.
"""

from __future__ import annotations

import torch

from ..optim import RobustKernel

_BATCHES = ((), (5,), (2, 3))


def check_robust_kernel(
    kernel: RobustKernel, *, dtype: torch.dtype, generator: torch.Generator
) -> None:
    """Check that `kernel` honours the `RobustKernel` contract on the CPU.

    `rho` and `weight` must keep the dtype and return (B...) for squared norms of the
    batch shapes (), (5,) and (2, 3). On `s = 0` and 64 squared norms drawn
    log-uniformly from [1e-4, 1e4], both must be finite, `rho(0) == 0` must hold, `rho`
    must never decrease in `s`, and `weight(s)` must equal `2 d rho / ds` measured by
    autograd. The plain loss `s / 2` has weight 1. The tolerance is 1e-5 in float32 and
    1e-10 in float64, relative to values above 1.

    Args:
        kernel: The kernel to check.
        dtype: The dtype of every check.
        generator: Draws the 64 squared norms.

    Raises:
        AssertionError: A part of the contract that `kernel` breaks.
    """
    for batch in _BATCHES:
        ones = torch.ones(batch, dtype=dtype)
        for name, values in (
            ("rho", kernel.rho(ones)),
            ("weight", kernel.weight(ones)),
        ):
            if values.dtype != dtype or values.shape != ones.shape:
                raise AssertionError(
                    f"{name}{batch} is {tuple(values.shape)} {values.dtype}, "
                    f"expected {batch} {dtype}"
                )

    # Zero and 64 log-uniform squared norms, sorted so that neighbours grow.
    tolerance = 1e-5 if dtype == torch.float32 else 1e-10
    exponents = 8.0 * torch.rand(64, generator=generator, dtype=dtype) - 4.0
    samples = torch.cat((torch.zeros(1, dtype=dtype), 10.0**exponents))
    squared_norm = samples.sort().values.requires_grad_()

    # The slope of rho by autograd, then rho and weight without the graph.
    rho = kernel.rho(squared_norm)
    (slope,) = torch.autograd.grad(rho.sum(), squared_norm)
    rho = rho.detach()
    weight = kernel.weight(squared_norm.detach())

    finite = bool(rho.isfinite().all() and weight.isfinite().all())
    if not finite:
        raise AssertionError("rho or weight is not finite on squared norms in [0, 1e4]")
    at_zero = rho[0].item()
    if abs(at_zero) > tolerance:
        raise AssertionError(f"rho(0) is {at_zero:.3e}, expected 0")

    # Each step of rho, relative to values above 1, never goes down.
    scale = rho.abs().clamp(min=1.0)
    decrease = ((rho[:-1] - rho[1:]) / scale[1:]).max().item()
    if decrease > tolerance:
        raise AssertionError(
            f"rho decreases by {decrease:.3e} between two growing squared norms"
        )

    # weight is twice the slope of rho. The error is relative where the expected
    # value is above 1, and absolute below.
    expected = 2.0 * slope
    relative = (weight - expected).abs() / expected.abs().clamp(min=1.0)
    error = relative.max().item()
    if error > tolerance:
        raise AssertionError(
            f"weight(s) == 2 d rho / ds: max error {error:.3e} > {tolerance:.1e}"
        )


__all__ = ["check_robust_kernel"]
