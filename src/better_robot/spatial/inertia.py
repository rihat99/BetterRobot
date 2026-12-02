"""Packed rigid-body inertias, their spatial matrix and their constructors.

An inertia is a `(..., 10)` tensor `[mass, cx, cy, cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`:
the mass, the centre of mass `c` in the body frame, and the symmetric rotational
inertia about the centre of mass (not the frame origin) in body-frame axes, its six
entries in MuJoCo's `fullinertia` order. It is not Pinocchio's
`Inertia.toDynamicParameters`, which holds `m c` and the inertia about the frame origin
as `[Ixx, Ixy, Iyy, Ixz, Iyz, Izz]`. The 6x6 matrix acting on linear-first twists is
`[[m I3, -m hat(c)], [m hat(c), I_c - m hat(c)^2]]`.

Every function is differentiable in its tensor inputs and broadcasts leading axes.
Every public function checks types, trailing shapes, dtypes and devices, and reads no
tensor value, except `inertia_of_mesh(..., check_mesh=True)`. `inertia_matrix`,
`rotational_inertia` and `inertia_from_mass_com` have unchecked `*_raw` twins for
callers whose inputs are already checked, and `inertia_matrix_from_mass_com_raw`
builds the matrix from unpacked parts for dynamics.
"""

from __future__ import annotations

from numbers import Real

import torch

from ..exceptions import ArgumentError, ShapeError
from ..lie.tangents import hat_so3_raw
from ..lie.checks import broadcast_batch, check_tensor, check_tensors
from .mesh import _check_face_table


def inertia_matrix(inertia: torch.Tensor) -> torch.Tensor:
    """Compute the spatial inertia matrix about the frame origin.

    It acts on linear-first twists: `inertia_matrix(inertia) @ twist` is the spatial
    momentum, a wrench with the linear part first. The blocks are
    `[[m I3, -m hat(c)], [m hat(c), I_c - m hat(c)^2]]`.

    Args:
        inertia: (..., 10) packed inertias.

    Returns:
        (..., 6, 6) spatial inertia matrices.

    Raises:
        TypeError: A non-tensor input.
        DtypeMismatchError: A non-floating dtype.
        ShapeError: A trailing size other than 10.
    """
    check_tensors(inertia=(inertia, (10,)))
    return inertia_matrix_raw(inertia)


def inertia_matrix_raw(inertia: torch.Tensor) -> torch.Tensor:
    """Compute `inertia_matrix` without input checks, for checked inputs.

    Args:
        inertia: (..., 10) packed inertias.

    Returns:
        (..., 6, 6) spatial inertia matrices.
    """
    return inertia_matrix_from_mass_com_raw(
        inertia[..., 0],
        inertia[..., 1:4],
        rotational_inertia=rotational_inertia_raw(inertia),
    )


def inertia_matrix_from_mass_com_raw(
    mass: torch.Tensor, com: torch.Tensor, *, rotational_inertia: torch.Tensor
) -> torch.Tensor:
    """Build the spatial inertia matrix from unpacked, checked parts.

    It serves in-library callers. Callers that hold the parts (dynamics' world
    inertias) skip the pack and unpack of `inertia_matrix_raw`. The parts share their
    leading axes.

    Args:
        mass: (...) mass.
        com: (..., 3) centre of mass.
        rotational_inertia: (..., 3, 3) symmetric rotational inertia about the centre
            of mass.

    Returns:
        (..., 6, 6) spatial inertia matrix about the frame origin.
    """
    # The parallel-axis shift of the rotational inertia to the frame origin.
    hat_com = hat_so3_raw(com)
    inertia_origin = rotational_inertia - mass[..., None, None] * (hat_com @ hat_com)

    eye = torch.eye(3, dtype=com.dtype, device=com.device)
    mass_eye = mass[..., None, None] * eye
    mass_hat = mass[..., None, None] * hat_com
    top = torch.cat((mass_eye, -mass_hat), dim=-1)
    bottom = torch.cat((mass_hat, inertia_origin), dim=-1)
    return torch.cat((top, bottom), dim=-2)


def rotational_inertia(inertia: torch.Tensor) -> torch.Tensor:
    """Compute the rotational inertia about the centre of mass.

    It is the symmetric matrix of the six stored entries, in body-frame axes.
    `inertia_matrix` adds the parallel-axis shift to the frame origin.

    Args:
        inertia: (..., 10) packed inertias.

    Returns:
        (..., 3, 3) rotational inertias.

    Raises:
        TypeError: A non-tensor input.
        DtypeMismatchError: A non-floating dtype.
        ShapeError: A trailing size other than 10.
    """
    check_tensors(inertia=(inertia, (10,)))
    return rotational_inertia_raw(inertia)


def rotational_inertia_raw(inertia: torch.Tensor) -> torch.Tensor:
    """Compute `rotational_inertia` without input checks, for checked inputs.

    Args:
        inertia: (..., 10) packed inertias.

    Returns:
        (..., 3, 3) rotational inertias.
    """
    ixx, iyy, izz, ixy, ixz, iyz = inertia[..., 4:10].unbind(dim=-1)
    return torch.stack(
        (
            torch.stack((ixx, ixy, ixz), dim=-1),
            torch.stack((ixy, iyy, iyz), dim=-1),
            torch.stack((ixz, iyz, izz), dim=-1),
        ),
        dim=-2,
    )


def inertia_from_mass_com(
    mass: torch.Tensor, com: torch.Tensor, *, rotational_inertia: torch.Tensor
) -> torch.Tensor:
    """Pack an inertia from its mass, centre of mass and rotational inertia.

    `rotational_inertia` is taken about the centre of mass in body-frame axes, and its
    symmetric part is stored. Leading axes broadcast.

    Args:
        mass: (...) mass.
        com: (..., 3) centre of mass.
        rotational_inertia: (..., 3, 3) rotational inertia about the centre of mass.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: A wrong trailing shape.
        DtypeMismatchError: A non-floating dtype, or one other than `mass`'s.
        DeviceMismatchError: A device other than `mass`'s.
    """
    check_tensors(
        mass=(mass, ()),
        com=(com, (3,)),
        rotational_inertia=(rotational_inertia, (3, 3)),
    )
    return inertia_from_mass_com_raw(mass, com, rotational_inertia=rotational_inertia)


def inertia_from_mass_com_raw(
    mass: torch.Tensor, com: torch.Tensor, *, rotational_inertia: torch.Tensor
) -> torch.Tensor:
    """Pack `inertia_from_mass_com` without input checks, for checked inputs.

    Args:
        mass: (...) mass.
        com: (..., 3) centre of mass.
        rotational_inertia: (..., 3, 3) rotational inertia about the centre of mass.

    Returns:
        (..., 10) packed inertia.
    """
    batch = broadcast_batch(mass.shape, com.shape[:-1], rotational_inertia.shape[:-2])

    symmetric = (rotational_inertia + rotational_inertia.mT) * 0.5

    # The six entries of the symmetric part, in MuJoCo's fullinertia order.
    entries = torch.stack(
        (
            symmetric[..., 0, 0],
            symmetric[..., 1, 1],
            symmetric[..., 2, 2],
            symmetric[..., 0, 1],
            symmetric[..., 0, 2],
            symmetric[..., 1, 2],
        ),
        dim=-1,
    )

    return torch.cat(
        (
            mass.expand(batch).unsqueeze(-1),
            com.expand(*batch, 3),
            entries.expand(*batch, 6),
        ),
        dim=-1,
    )


def inertia_of_sphere(mass: torch.Tensor, *, radius: torch.Tensor) -> torch.Tensor:
    """Compute the packed inertia of a solid sphere centred at the origin.

    The rotational inertia is `2/5 m r^2` about every axis.

    Args:
        mass: (...) mass.
        radius: (...) radius.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: A wrong trailing shape.
        DtypeMismatchError: A non-floating dtype, or one other than `mass`'s.
        DeviceMismatchError: A device other than `mass`'s.
    """
    check_tensors(mass=(mass, ()), radius=(radius, ()))
    moment = (2.0 / 5.0) * mass * radius**2
    return _principal(mass, moment, moment, moment)


def inertia_of_box(mass: torch.Tensor, *, size: torch.Tensor) -> torch.Tensor:
    """Compute the packed inertia of a solid box centred at the origin.

    The edges lie along the axes, and `Ixx = m (ly^2 + lz^2) / 12` and likewise.

    Args:
        mass: (...) mass.
        size: (..., 3) full edge lengths `[lx, ly, lz]`.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: A wrong trailing shape.
        DtypeMismatchError: A non-floating dtype, or one other than `mass`'s.
        DeviceMismatchError: A device other than `mass`'s.
    """
    check_tensors(mass=(mass, ()), size=(size, (3,)))
    lx, ly, lz = size.unbind(dim=-1)
    k = mass / 12.0
    return _principal(
        mass, k * (ly**2 + lz**2), k * (lx**2 + lz**2), k * (lx**2 + ly**2)
    )


def inertia_of_capsule(
    mass: torch.Tensor, *, radius: torch.Tensor, length: torch.Tensor
) -> torch.Tensor:
    """Compute the packed inertia of a solid capsule centred at the origin.

    The axis lies along z. The capsule is a cylinder of `length` and `radius` capped by
    two hemispheres of `radius`. The mass splits between the parts by volume, as in
    Pinocchio's `Inertia.FromCapsule`.

    Args:
        mass: (...) mass.
        radius: (...) radius of the cylinder and the hemispheres.
        length: (...) length of the cylinder.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: A wrong trailing shape.
        DtypeMismatchError: A non-floating dtype, or one other than `mass`'s.
        DeviceMismatchError: A device other than `mass`'s.
    """
    check_tensors(mass=(mass, ()), radius=(radius, ()), length=(length, ()))

    # Volume fractions with the common pi r^2 cancelled, so that a capsule of radius 0
    # (a rod) is not 0 / 0. The clamp keeps a point (radius and length 0), whose
    # moments are all 0, finite too.
    total = (length + (4.0 / 3.0) * radius).clamp_min(torch.finfo(radius.dtype).tiny)
    cylinder_mass = mass * length / total
    hemisphere_mass = mass * (2.0 / 3.0) * radius / total

    # A hemisphere's centroid sits 3r/8 from its flat face, and its moment about a
    # transverse axis through the centroid is 83/320 m r^2. The parallel-axis shift
    # then runs from that centroid to the capsule centre.
    centroid_distance = 0.5 * length + 0.375 * radius
    cylinder_transverse = cylinder_mass * (length**2 / 12.0 + radius**2 / 4.0)
    transverse = cylinder_transverse + 2.0 * hemisphere_mass * (
        (83.0 / 320.0) * radius**2 + centroid_distance**2
    )
    axial = 0.5 * cylinder_mass * radius**2 + 2.0 * hemisphere_mass * 0.4 * radius**2
    return _principal(mass, transverse, transverse, axial)


def inertia_of_ellipsoid(
    mass: torch.Tensor, *, semi_axes: torch.Tensor
) -> torch.Tensor:
    """Compute the packed inertia of a solid ellipsoid centred at the origin.

    The axes lie along x, y and z, and `Ixx = m (b^2 + c^2) / 5` and likewise.

    Args:
        mass: (...) mass.
        semi_axes: (..., 3) semi-axes `[a, b, c]`.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: A wrong trailing shape.
        DtypeMismatchError: A non-floating dtype, or one other than `mass`'s.
        DeviceMismatchError: A device other than `mass`'s.
    """
    check_tensors(mass=(mass, ()), semi_axes=(semi_axes, (3,)))
    a, b, c = semi_axes.unbind(dim=-1)
    k = mass / 5.0
    return _principal(mass, k * (b**2 + c**2), k * (a**2 + c**2), k * (a**2 + b**2))


def inertia_of_mesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    density: float | torch.Tensor = 1.0,
    check_mesh: bool = False,
) -> torch.Tensor:
    """Compute the packed inertia of a solid bounded by a closed triangle mesh.

    The solid has a uniform `density`. Each face and the origin span a signed
    tetrahedron whose volume, first and second moments are summed in closed form, after
    the origin moves to the vertex mean to limit cancellation.

    Args:
        vertices: (..., V, 3) mesh vertices. The leading axes are a batch that stays
            differentiable.
        faces: (F, 3) int32 or int64 triangles on the device of `vertices`, shared by
            the batch. They bound a closed, non-self-intersecting, consistently wound
            surface, in either global winding. `orient_faces_by_component` repairs
            mixed winding.
        density: A number, or a tensor of shape `()` or `vertices.shape[:-2]` on the
            dtype and device of `vertices`. The default 1 gives the inertia per unit
            density, whose mass is the volume.
        check_mesh: Also read the values, one host sync per check. Without it, the
            input that would raise `ArgumentError` gives a meaningless or non-finite
            result.

    Returns:
        (..., 10) packed inertia.

    Raises:
        TypeError: A non-tensor.
        ShapeError: A wrong shape.
        DtypeMismatchError: A wrong dtype.
        DeviceMismatchError: A wrong device.
        ArgumentError: With `check_mesh=True`, non-finite vertices, a face id outside
            `[0, V)`, a density that is not finite and positive, or a degenerate
            enclosed volume.
    """
    _check_mesh_structure(vertices, faces)
    rho = _density_tensor(density, vertices)
    if check_mesh:
        _check_mesh_values(vertices, faces, rho)

    # The signed-tetrahedron sums are translation invariant for a closed surface, so
    # centring first avoids catastrophic cancellation when the body-frame origin is far
    # from a small mesh.
    integration_origin = vertices.mean(dim=-2)
    centered = vertices - integration_origin.unsqueeze(-2)
    triangles = centered[..., faces, :]
    a, b, c = triangles.unbind(dim=-2)

    # Volume and first moment.
    signed_face_volume = (a * torch.cross(b, c, dim=-1)).sum(dim=-1) / 6.0
    face_sum = a + b + c
    signed_volume = signed_face_volume.sum(dim=-1)
    signed_first = (signed_face_volume.unsqueeze(-1) * face_sum / 4.0).sum(dim=-2)

    # Second moment.
    outer_sum = face_sum.unsqueeze(-1) * face_sum.unsqueeze(-2)
    outer_sum = outer_sum + a.unsqueeze(-1) * a.unsqueeze(-2)
    outer_sum = outer_sum + b.unsqueeze(-1) * b.unsqueeze(-2)
    outer_sum = outer_sum + c.unsqueeze(-1) * c.unsqueeze(-2)
    signed_second = (signed_face_volume[..., None, None] * outer_sum / 20.0).sum(dim=-3)

    # Reversing every face reverses all three signed integrals. Folding the global
    # orientation keeps mass and inertia physical for either winding.
    orientation = torch.where(
        signed_volume < 0.0,
        -torch.ones_like(signed_volume),
        torch.ones_like(signed_volume),
    )
    volume = signed_volume * orientation
    first = signed_first * orientation.unsqueeze(-1)
    second = signed_second * orientation[..., None, None]

    # The opt-in check of the enclosed volume, one host sync.
    if check_mesh:
        scale = torch.linalg.vector_norm(centered, dim=-1).amax(dim=-1)
        if bool(torch.any(volume <= torch.finfo(vertices.dtype).eps * scale.pow(3))):
            raise ArgumentError(
                "mesh has zero or numerically degenerate enclosed volume; "
                "faces must define a closed, consistently wound surface"
            )

    # The rotational inertia per unit density about the centre of mass, from the
    # central second moment S as trace(S) I3 - S.
    com_local = first / volume.unsqueeze(-1)
    central_second_per_density = second - volume[..., None, None] * (
        com_local.unsqueeze(-1) * com_local.unsqueeze(-2)
    )
    eye = torch.eye(3, dtype=vertices.dtype, device=vertices.device)
    trace = central_second_per_density.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    inertia_per_density = trace[..., None, None] * eye - central_second_per_density
    return inertia_from_mass_com_raw(
        rho * volume,
        com_local + integration_origin,
        rotational_inertia=rho[..., None, None] * inertia_per_density,
    )


def _check_mesh_structure(vertices: torch.Tensor, faces: torch.Tensor) -> None:
    """Raise unless the types, shapes and devices of a mesh are valid.

    `vertices` must be floating `(..., V >= 4, 3)` and `faces` integer `(F >= 1, 3)`,
    on one device.
    """
    check_tensors(vertices=(vertices, ()))
    if vertices.ndim < 2 or vertices.shape[-1] != 3:
        raise ShapeError(
            f"vertices must have shape (..., V, 3), got {tuple(vertices.shape)}"
        )
    if vertices.shape[-2] < 4:
        raise ShapeError("vertices must contain at least four points")
    _check_face_table(faces, device=vertices.device)


def _density_tensor(
    density: float | torch.Tensor, vertices: torch.Tensor
) -> torch.Tensor:
    """Return `density` as a tensor of shape `()` or `vertices.shape[:-2]`.

    The tensor is in the dtype and on the device of `vertices`.
    """
    if isinstance(density, torch.Tensor):
        check_tensor(
            "density",
            density,
            shape=(),
            dtype=vertices.dtype,
            device=vertices.device,
            owner="vertices",
        )
        rho = density
    elif isinstance(density, Real) and not isinstance(density, bool):
        # A Python density becomes one scalar tensor.
        rho = vertices.new_tensor(float(density))  # bench-ok: a Python density
    else:
        raise TypeError("density must be a real number or a floating torch.Tensor")

    batch_shape = tuple(vertices.shape[:-2])
    if tuple(rho.shape) not in ((), batch_shape):
        raise ShapeError(
            "density must be scalar or have the mesh batch shape "
            f"{batch_shape}, got {tuple(rho.shape)}"
        )
    return rho


def _check_mesh_values(
    vertices: torch.Tensor, faces: torch.Tensor, density: torch.Tensor
) -> None:
    """Raise `ArgumentError` for mesh values that an inertia cannot use.

    These are non-finite vertices, out-of-range face ids, or a density that is not
    finite and positive.
    """
    if not bool(torch.isfinite(vertices).all()):  # bench-ok: opt-in check_mesh
        raise ArgumentError("vertices must contain only finite values")

    if bool(torch.any(faces < 0)) or bool(  # bench-ok: opt-in check_mesh
        torch.any(faces >= vertices.shape[-2])
    ):
        raise ArgumentError("faces contains a vertex index outside the vertices table")

    if not bool(torch.isfinite(density).all()) or bool(  # bench-ok: opt-in check_mesh
        torch.any(density <= 0.0)
    ):
        raise ArgumentError("density must contain only finite positive values")


def _principal(
    mass: torch.Tensor, ixx: torch.Tensor, iyy: torch.Tensor, izz: torch.Tensor
) -> torch.Tensor:
    """Pack a `(..., 10)` inertia with its centre of mass at the origin.

    Its principal axes lie along x, y and z.
    """
    mass, ixx, iyy, izz = torch.broadcast_tensors(mass, ixx, iyy, izz)
    zero = torch.zeros_like(mass)
    return torch.stack(
        (mass, zero, zero, zero, ixx, iyy, izz, zero, zero, zero), dim=-1
    )
