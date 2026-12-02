"""Weighted batched Umeyama similarity alignment."""

from __future__ import annotations

import pytest
import torch

from better_robot.exceptions import (
    ArgumentError,
    DeviceMismatchError,
    DtypeMismatchError,
)
from better_robot.lie import so3, umeyama


def _transform(
    source: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """Apply a batched similarity to (..., N, 3) points.

    The scale is (...), the rotation (..., 3, 3) and the translation (..., 3).
    """
    return (
        scale[..., None, None] * torch.einsum("...ij,...nj->...ni", rotation, source)
        + translation[..., None, :]
    )


def test_umeyama_recovers_known_batched_similarity() -> None:
    """`umeyama` recovers a known batched similarity from weighted points."""
    generator = torch.Generator().manual_seed(17)
    source = torch.randn((2, 3, 12, 3), generator=generator, dtype=torch.float64)
    euler = torch.randn((2, 3, 3), generator=generator, dtype=torch.float64) * 0.4
    rotation = so3.to_matrix(so3.from_euler(euler))
    scale = torch.rand((2, 3), generator=generator, dtype=torch.float64) + 0.5
    translation = torch.randn((2, 3, 3), generator=generator, dtype=torch.float64)
    target = _transform(source, scale, rotation, translation)

    fitted_scale, fitted_rotation, fitted_translation = umeyama(
        source, target, weights=torch.linspace(0.2, 1.0, 12, dtype=torch.float64)
    )

    torch.testing.assert_close(fitted_scale, scale)
    torch.testing.assert_close(fitted_rotation, rotation)
    torch.testing.assert_close(fitted_translation, translation)


def test_umeyama_reflection_fix_returns_proper_rotation() -> None:
    """A reflected target still gives a proper rotation, with determinant 1."""
    generator = torch.Generator().manual_seed(5)
    source = torch.randn((15, 3), generator=generator, dtype=torch.float64)
    reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    target = source @ reflection.mT

    _, rotation, _ = umeyama(source, target)

    torch.testing.assert_close(
        torch.linalg.det(rotation), torch.tensor(1.0, dtype=rotation.dtype)
    )


def test_umeyama_weights_downweight_outlier() -> None:
    """A zero weight on an outlier recovers the similarity, unlike no weights."""
    generator = torch.Generator().manual_seed(8)
    source = torch.randn((10, 3), generator=generator, dtype=torch.float64)
    euler = torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64)
    rotation = so3.to_matrix(so3.from_euler(euler))
    scale = torch.tensor(1.4, dtype=torch.float64)
    translation = torch.tensor([0.2, -0.5, 0.7], dtype=torch.float64)

    # The last point becomes an outlier far from the clean target.
    clean_target = _transform(source, scale, rotation, translation)
    target = clean_target.clone()
    target[-1] += torch.tensor([20.0, -15.0, 9.0], dtype=torch.float64)

    unweighted = umeyama(source, target)
    weights = torch.ones(10, dtype=torch.float64)
    weights[-1] = 0.0
    weighted = umeyama(source, target, weights=weights)

    unweighted_error = (
        (unweighted[0] - scale).abs()
        + (unweighted[1] - rotation).norm()
        + (unweighted[2] - translation).norm()
    )
    weighted_error = (
        (weighted[0] - scale).abs()
        + (weighted[1] - rotation).norm()
        + (weighted[2] - translation).norm()
    )

    assert weighted_error < unweighted_error * 1e-6
    torch.testing.assert_close(weighted[0], scale)
    torch.testing.assert_close(weighted[1], rotation)
    torch.testing.assert_close(weighted[2], translation)


def test_umeyama_rigid_fit_disables_scale() -> None:
    """With `estimate_scale=False` the fit gives scale 1 and the rigid motion."""
    generator = torch.Generator().manual_seed(12)
    source = torch.randn((9, 3), generator=generator, dtype=torch.float64)
    euler = torch.tensor([-0.2, 0.1, 0.3], dtype=torch.float64)
    rotation = so3.to_matrix(so3.from_euler(euler))
    translation = torch.tensor([-0.4, 0.6, 0.2], dtype=torch.float64)
    target = _transform(source, torch.tensor(1.0), rotation, translation)

    scale, fitted_rotation, fitted_translation = umeyama(
        source, target, estimate_scale=False
    )

    torch.testing.assert_close(scale, torch.tensor(1.0, dtype=source.dtype))
    torch.testing.assert_close(fitted_rotation, rotation)
    torch.testing.assert_close(fitted_translation, translation)


def test_umeyama_gradients_are_finite() -> None:
    """Gradients of `umeyama` reach the source and are finite."""
    generator = torch.Generator().manual_seed(21)
    source = torch.randn(
        (11, 3), generator=generator, dtype=torch.float64, requires_grad=True
    )
    target = torch.randn((11, 3), generator=generator, dtype=torch.float64)
    scale, rotation, translation = umeyama(source, target)

    loss = scale.square() + rotation.square().sum() + translation.square().sum()
    loss.backward()
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()


def test_umeyama_rejects_mismatched_dtypes() -> None:
    """`umeyama` rejects a target or weights of another dtype than the source."""
    generator = torch.Generator().manual_seed(3)
    source = torch.randn((5, 3), generator=generator, dtype=torch.float32)
    target = torch.randn((5, 3), generator=generator, dtype=torch.float64)

    with pytest.raises(
        DtypeMismatchError,
        match=r"target.dtype=torch.float64 != source.dtype=torch.float32",
    ):
        umeyama(source, target)

    with pytest.raises(
        DtypeMismatchError,
        match=r"weights.dtype=torch.float64 != source.dtype=torch.float32",
    ):
        umeyama(source, source.clone(), weights=torch.ones(5, dtype=torch.float64))


def test_umeyama_rejects_mismatched_devices() -> None:
    """`umeyama` rejects a target or weights on another device than the source.

    The device check precedes every value read, so a `meta` tensor exercises it on
    any machine.
    """
    generator = torch.Generator().manual_seed(4)
    source = torch.randn((5, 3), generator=generator)
    target = torch.randn((5, 3), generator=generator).to("meta")

    with pytest.raises(
        DeviceMismatchError, match=r"target.device=meta != source.device=cpu"
    ):
        umeyama(source, target)

    with pytest.raises(
        DeviceMismatchError, match=r"weights.device=meta != source.device=cpu"
    ):
        umeyama(source, source.clone(), weights=torch.ones(5, device="meta"))


@pytest.mark.parametrize(
    ("source", "target", "error", "match"),
    [
        pytest.param(
            [[0.0, 0.0, 0.0]] * 3,
            torch.zeros(3, 3),
            TypeError,
            "source must be a torch.Tensor, got list",
            id="list",
        ),
        pytest.param(
            torch.zeros(3, 2),
            torch.zeros(3, 2),
            ValueError,
            r"shape \(\.\.\., 3\), got \(3, 2\)",
            id="not-3d",
        ),
        pytest.param(
            torch.zeros(3),
            torch.zeros(3),
            ValueError,
            r"shape \(\.\.\., N, 3\)",
            id="no-point-axis",
        ),
        pytest.param(
            torch.zeros(4, 3),
            torch.zeros(3, 3),
            ValueError,
            "the same N",
            id="n-mismatch",
        ),
        pytest.param(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            ValueError,
            "at least 3 points",
            id="two-points",
        ),
        pytest.param(
            torch.zeros(3, 3, dtype=torch.int64),
            torch.zeros(3, 3),
            DtypeMismatchError,
            "not float32 or float64",
            id="int",
        ),
    ],
)
def test_umeyama_rejects_malformed_point_sets(
    source, target, error: type, match: str
) -> None:
    """`umeyama` rejects each malformed point set with its error."""
    with pytest.raises(error, match=match):
        umeyama(source, target)


@pytest.mark.parametrize(
    ("weights", "error", "match"),
    [
        pytest.param([1.0] * 5, TypeError, "weights must be a torch.Tensor", id="list"),
        pytest.param(
            torch.ones(4), ValueError, r"weights must broadcast to \(5,\)", id="wrong-n"
        ),
    ],
)
def test_umeyama_rejects_malformed_weights(weights, error: type, match: str) -> None:
    """`umeyama` rejects weights that are no tensor or do not broadcast."""
    generator = torch.Generator().manual_seed(8)
    source = torch.randn((5, 3), generator=generator)
    with pytest.raises(error, match=match):
        umeyama(source, source.clone(), weights=weights)


@pytest.mark.parametrize(
    ("input_name", "nonfinite"), [("source", torch.nan), ("target", torch.inf)]
)
def test_umeyama_rejects_nonfinite_point_inputs(
    input_name: str, nonfinite: float
) -> None:
    """With `check_values`, a NaN or inf point raises an ArgumentError."""
    generator = torch.Generator().manual_seed(6)
    source = torch.randn((5, 3), generator=generator)
    target = torch.randn((5, 3), generator=generator)
    value = source if input_name == "source" else target
    value[0, 0] = nonfinite

    with pytest.raises(
        ArgumentError, match="source and target must contain only finite values"
    ):
        umeyama(source, target, check_values=True)


@pytest.mark.parametrize("nonfinite", [torch.nan, torch.inf, -torch.inf])
def test_umeyama_rejects_nonfinite_weights(nonfinite: float) -> None:
    """With `check_values`, a non-finite weight raises an ArgumentError."""
    generator = torch.Generator().manual_seed(7)
    source = torch.randn((5, 3), generator=generator)
    weights = torch.ones(5)
    weights[0] = nonfinite

    with pytest.raises(ArgumentError, match="weights must be finite and non-negative"):
        umeyama(source, source.clone(), weights=weights, check_values=True)


def test_umeyama_rejects_zero_weights_and_a_point_set_without_spread_when_asked() -> (
    None
):
    """With `check_values`, zero weights or a point set without spread raise."""
    generator = torch.Generator().manual_seed(7)
    source = torch.randn((5, 3), generator=generator)
    with pytest.raises(ArgumentError, match="weights must have a positive sum"):
        umeyama(source, source.clone(), weights=torch.zeros(5), check_values=True)

    with pytest.raises(
        ArgumentError, match="source point set has zero weighted variance"
    ):
        umeyama(source[:1].expand(5, 3), source, check_values=True)


def test_umeyama_rejects_negative_weights_when_asked() -> None:
    """With `check_values`, a negative weight raises an ArgumentError.

    Without `check_values` no value is read, which
    `tests/contract/test_internal_checks.py` enforces.
    """
    generator = torch.Generator().manual_seed(7)
    source = torch.randn((5, 3), generator=generator, dtype=torch.float64)
    weights = -torch.ones(5, dtype=torch.float64)
    with pytest.raises(ArgumentError, match="weights must be finite and non-negative"):
        umeyama(source, source.clone(), weights=weights, check_values=True)
