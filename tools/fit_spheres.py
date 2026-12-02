"""Fit spheres to the collision shapes of a robot description and write the file ``collision.load_spheres`` reads.

Per body, in the body's frame, at most `--count` spheres hold the body's shapes (`fit`).
The fit is a greedy cover whose overshoot past the surface is the smallest that a
bisection finds. Each radius then shrinks to the points it holds with the most room. A
sample ten times denser widens it again where a point fell between the fitted ones.
Centres are rounded to 0.1 mm, and radii are rounded up with 0.1 mm added.

With `--mirror`, a `left_` body is fitted with its mirrored `right_` twin, and the
right body gets the mirror image. Every other body is fitted symmetric about its plane
y = 0 (the sagittal plane), so mirrored pairs behave alike. `--sole BODY` keeps BODY's
spheres within 5 mm below its lowest point along its z axis, so a floor constraint
holds a foot at its sole.

The ignore list follows MoveIt's rules, checked on the shapes themselves with coal
(from Pinocchio, in the `test-oracles` group). A frame pair that `self_collision_pairs`
keeps is ignored for one of three reasons:

- "never": its shapes collide in none of 100000 random configurations within the joint
  limits (torch generator seed 0), nor at the neutral configuration.
- "always": its shapes collide in all of those random configurations.
- "neutral" (MoveIt's "default"): its shapes collide at the neutral configuration.

Each entry carries its reason. Every other pair whose spheres overlap at the neutral
configuration has both bodies fitted again, with each sphere reaching at most halfway
across the shapes' gap there. Near the other body the spheres give up holding the
shapes, and the report's gap says by how much.

The report measures two quantities per body, on a third sample that the fit never saw.
The gap is how far a surface point lies outside every sphere. The overshoot is how far
the surface of the union of spheres lies from the nearest surface point.

    uv run --extra meshes --extra demos --group test-oracles \\
        python tools/fit_spheres.py DESCRIPTION OUTPUT --default 2 \\
        --count panda_link0=3 --visual left_rubber_hand --mirror \\
        --sole left_ankle_roll_link

DESCRIPTION is a URDF or MJCF file whose meshes resolve beside it, or the name of a
`robot_descriptions` module (`g1_description`). Such a module fetches the description
into its cache on first use. The file's `command` records the call. Run it from the
repository root.
"""  # noqa: E501, W505

from __future__ import annotations

import argparse
import importlib
import json
import math
import shlex
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import coal
import numpy as np
import torch
import trimesh

from better_robot import collision, forward_kinematics, io
from better_robot.model import Box, Capsule, Cylinder, Geometry, Mesh, Model, Sphere

# Random configurations of the shape check, and the seed of their generator.
CONFIGURATIONS, SEED = 100000, 0

# How far in metres a sole's spheres may reach below its lowest point, and the share of
# the gap to a partner's shapes that a sphere may reach across.
SOLE, REACH = 0.005, 0.5

# A point times MIRROR is its mirror image in the plane y = 0.
MIRROR = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)


def body_mesh(
    geometry: Geometry, body: int, root: Path, *, visual: bool
) -> trimesh.Trimesh | None:
    """Join the collision shapes of one body into one mesh in the body's frame.

    Args:
        geometry: The shapes of the model.
        body: Index of the body.
        root: Folder that mesh URIs resolve under.
        visual: Take the display shapes instead of the collision shapes.

    Returns:
        The joined mesh, or None when the body has no such shape.
    """
    meshes = []
    for attached in geometry.shapes:
        if attached.body != body or attached.collision == visual:
            continue

        # Each shape as a mesh in its own frame. A package URI drops its package name.
        shape = attached.shape
        if isinstance(shape, Mesh):
            uri = (
                shape.uri.removeprefix("package://").partition("/")[2]
                if shape.uri.startswith("package://")
                else shape.uri
            )
            mesh = trimesh.load(root / uri, force="mesh")
            mesh.apply_scale(shape.scale)
        elif isinstance(shape, Box):
            mesh = trimesh.creation.box(extents=shape.size)
        elif isinstance(shape, Cylinder):
            mesh = trimesh.creation.cylinder(
                radius=shape.radius, height=shape.length, sections=64
            )
        elif isinstance(shape, Capsule):
            mesh = trimesh.creation.capsule(radius=shape.radius, height=shape.length)
        elif isinstance(shape, Sphere):
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=shape.radius)

        # The placement moves the mesh into the body's frame. Trimesh takes the
        # quaternion scalar first.
        x, y, z, qx, qy, qz, qw = shape.placement
        transform = trimesh.transformations.quaternion_matrix([qw, qx, qy, qz])
        transform[:3, 3] = (x, y, z)
        meshes.append(mesh.apply_transform(transform))

    return trimesh.util.concatenate(meshes) if meshes else None


def points_of(mesh: trimesh.Trimesh, samples: int, seed: int) -> torch.Tensor:
    """Return the vertices of a mesh followed by points sampled on its surface.

    Args:
        mesh: The mesh to sample.
        samples: Number of area-weighted surface points.
        seed: Seed of the surface sample.

    Returns:
        (N, 3) the vertices, then the `samples` surface points.
    """
    surface, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    return torch.from_numpy(np.concatenate([mesh.vertices, surface]))


def fit(
    mesh: trimesh.Trimesh,
    count: int,
    samples: int,
    *,
    symmetric: bool = False,
    cap: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit at most `count` spheres that hold a mesh.

    A candidate centre c lies in the convex hull or on the surface, at depth d(c) from
    the nearest surface point. With an overshoot delta its sphere has radius
    d(c) + delta, so it reaches at most delta past the surface of a solid that holds c.
    The targets are surface points and, for a closed mesh, points inside it. A
    bisection finds the smallest delta for which the greedy cover holds every target
    with `count` spheres. The greedy cover takes, in turn, the sphere that holds the
    most uncovered targets. Each radius then shrinks to the targets it holds with the
    most room, and grows again to hold a sample ten times denser.

    Args:
        mesh: The shapes to hold.
        count: Largest number of spheres.
        samples: Number of surface points of the fit.
        symmetric: The spheres hold `mesh` and its mirror image in the plane y = 0,
            and they come in mirror pairs (a sphere on the plane is its own pair).
            The fit runs on the half y >= 0.
        cap: Maps centres (M, 3) to a bound (M,) on each radius. The targets that
            `count` capped spheres do not hold are given up.

    Returns:
        (K, 3) centres and (K,) radii of the spheres.
    """
    # The fit's surface points, a sample ten times denser, and random points of the
    # mesh's bounding box that lie in its convex hull and, for a closed mesh, inside it.
    surface = points_of(mesh, samples, seed=0)[-samples:]
    dense = points_of(mesh, 10 * samples, seed=1)
    generator = np.random.default_rng(0)
    box = torch.from_numpy(generator.uniform(*mesh.bounds, size=(samples, 3)))
    hull = box[inside(mesh.convex_hull, box)]
    solid = hull[inside(mesh, hull)] if mesh.is_watertight else hull[:0]
    candidates = torch.cat([hull, surface[::4]])

    # With `symmetric`, a point and its mirror image fold onto the same point of the
    # half y >= 0. Hull points moved onto the plane y = 0 add candidates for spheres
    # that are their own pair.
    if symmetric:

        def fold(points: torch.Tensor) -> torch.Tensor:
            return points * torch.where(points[:, 1:2] < 0, MIRROR, 1.0)

        surface, dense, solid = fold(surface), fold(dense), fold(solid)
        candidates = torch.cat([fold(candidates), hull * MIRROR.clamp(min=0)])

    # The targets to hold. With `symmetric`, a candidate off the plane costs two of the
    # `count` spheres, itself and its twin.
    targets = torch.cat([surface, solid])
    cost = (
        1 + (candidates[:, 1] > 0).long()
        if symmetric
        else torch.ones(len(candidates), dtype=torch.long)
    )

    # Each candidate's depth, the overshoot its cap leaves it (room), and the overshoot
    # it needs to hold each target (reach).
    depth = torch.cat(
        [torch.cdist(chunk, surface).amin(1) for chunk in candidates.split(2048)]
    )
    room = torch.full_like(depth, math.inf)
    if cap is not None:
        room = cap(candidates) - depth
        if symmetric:
            room = room.minimum(cap(candidates * MIRROR) - depth)
    reach = torch.cdist(candidates, targets) - depth[:, None]

    # Under the caps, keep the targets that `count` spheres can hold at any overshoot.
    # The others are given up.
    if cap is not None:
        _, uncovered = greedy_cover(reach <= room[:, None], count, cost)
        targets = targets[~uncovered]
        reach = reach[:, ~uncovered]

    # Bisect the overshoot for the smallest one at which the greedy cover holds every
    # target.
    low, high = 0.0, float(reach.max())
    for _ in range(30):
        middle = (low + high) / 2
        holds = reach <= room.clamp(max=middle)[:, None]
        _, uncovered = greedy_cover(holds, count, cost)
        low, high = (middle, high) if uncovered.any() else (low, middle)
    holds = reach <= room.clamp(max=high)[:, None]
    chosen, _ = greedy_cover(holds, count, cost)
    centres = candidates[chosen]
    radii = depth[chosen] + room[chosen].clamp(max=high)

    # Give each target to the sphere that holds it with the most room, and shrink each
    # radius to its targets.
    for _ in range(20):
        distance = torch.cdist(targets, centres)
        member = (distance - radii).argmin(1)[:, None] == torch.arange(len(radii))
        radii = distance.where(member, 0).amax(0)

    # Points between the fitted samples can lie just outside, so a sample ten times
    # denser widens the radii, within the caps.
    distance = torch.cdist(dense, centres)
    member = (distance - radii).argmin(1)[:, None] == torch.arange(len(radii))
    widened = distance.where(member, 0).amax(0)
    radii = widened.maximum(radii)
    if cap is not None:
        radii = radii.minimum(cap(centres))
        if symmetric:
            radii = radii.minimum(cap(centres * MIRROR))

    # Each sphere off the plane gets its mirror twin.
    if symmetric:
        twins = centres[:, 1] > 0
        centres = torch.cat([centres, centres[twins] * MIRROR])
        radii = torch.cat([radii, radii[twins]])
    return centres, radii


def inside(mesh: trimesh.Trimesh, points: torch.Tensor) -> torch.Tensor:
    """Test which points lie inside a closed mesh, by their winding number.

    The winding number of a point is the solid angle that the mesh's triangles span
    seen from the point, over 4 pi. It is 1 inside, 2 inside two overlapping parts and
    0 outside. Trimesh's own test casts rays with Embree, and its answer changes from
    one call to the next.

    Args:
        mesh: A closed mesh.
        points: (N, 3) points to test.

    Returns:
        (N,) whether each point lies inside.
    """
    triangles = torch.tensor(mesh.triangles)
    turns = []
    for chunk in points.split(64):
        # The corners of each triangle seen from each point, and their lengths.
        a, b, c = (triangles[None, :, k] - chunk[:, None] for k in range(3))
        la = a.norm(dim=-1)
        lb = b.norm(dim=-1)
        lc = c.norm(dim=-1)

        # Half the solid angle of a triangle is atan2(numerator, denominator), the
        # formula of Van Oosterom and Strackee.
        numerator = (a * torch.cross(b, c, dim=-1)).sum(-1)
        denominator = (
            la * lb * lc
            + (a * b).sum(-1) * lc
            + (a * c).sum(-1) * lb
            + (b * c).sum(-1) * la
        )
        half_angles = torch.atan2(numerator, denominator)
        turns.append(half_angles.sum(-1) / (2 * math.pi))

    return torch.cat(turns).abs() > 0.5


def greedy_cover(
    holds: torch.Tensor, count: int, cost: torch.Tensor
) -> tuple[list[int], torch.Tensor]:
    """Pick candidates greedily, each one holding the most uncovered targets.

    A pick is the candidate that holds the most uncovered targets among those that the
    budget left still affords. The picks stop when every target is held, when no
    budget is left, or when no affordable candidate holds an uncovered target.

    Args:
        holds: (M, T) whether candidate m holds target t.
        count: The budget, in spheres.
        cost: (M,) spheres that each candidate costs of the budget.

    Returns:
        The picked rows of `holds`, and (T,) whether each target is left uncovered.
    """
    uncovered = torch.ones(holds.shape[1], dtype=torch.bool)
    chosen = []
    spent = 0

    while uncovered.any() and spent < count:
        gain = (holds & uncovered).sum(1).masked_fill(cost > count - spent, -1)
        best = int(gain.argmax())
        if int(gain[best]) <= 0:
            break
        chosen.append(best)
        spent += int(cost[best])
        uncovered &= ~holds[best]
    return chosen, uncovered


def rounded(centres: torch.Tensor, radii: torch.Tensor) -> list[list[float]]:
    """Round spheres to rows [x, y, z, radius] at 0.1 mm.

    A radius is rounded up and widened by 0.1 mm for the rounding of its centre.

    Args:
        centres: (K, 3) sphere centres.
        radii: (K,) sphere radii.

    Returns:
        One row per sphere.
    """
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return [
        [round(float(value), 4) + 0.0 for value in centre]
        + [round(math.ceil(float(radius) * 1e4) / 1e4 + 1e-4, 4)]
        for centre, radius in zip(centres, radii, strict=True)
    ]


def measure(
    mesh: trimesh.Trimesh, spheres: torch.Tensor, samples: int
) -> tuple[float, float, float]:
    """Measure how well spheres hold a mesh, on a sample the fit never saw.

    Args:
        mesh: The shapes that the spheres hold.
        spheres: (K, 4) rows [x, y, z, radius].
        samples: Number of surface points of the fit. The sample here is ten times
            denser.

    Returns:
        The largest gap, the mean overshoot and the largest overshoot, in metres.
    """
    points = points_of(mesh, 10 * samples, seed=2)
    centres = spheres[:, :3]
    radii = spheres[:, 3]

    # The gap: how far a point lies outside every sphere.
    outside = (torch.cdist(points, centres) - radii).min(1).values
    gap = outside.clamp(min=0).max()

    # The union's surface: points of each sphere that lie outside every other sphere,
    # in 500 nearly even directions (a Fibonacci lattice on the unit sphere).
    golden = torch.arange(500, dtype=points.dtype) + 0.5
    polar = torch.acos(1 - 2 * golden / 500)
    azimuth = math.pi * (1 + 5**0.5) * golden
    unit = torch.stack(
        [polar.sin() * azimuth.cos(), polar.sin() * azimuth.sin(), polar.cos()], dim=1
    )
    shell = (centres[:, None] + radii[:, None, None] * unit).reshape(-1, 3)
    hidden = torch.cdist(shell, centres) - radii < -1e-9
    surface = shell[~hidden.any(1)]

    # The overshoot: how far each point of the union's surface lies from the nearest
    # sampled point of the mesh.
    overshoot = torch.cat(
        [torch.cdist(chunk, points).min(1).values for chunk in surface.split(4096)]
    )
    return float(gap), float(overshoot.mean()), float(overshoot.max())


def shape_model(mesh: trimesh.Trimesh) -> coal.BVHModelOBBRSS:
    """Build the coal collision model of a mesh.

    Args:
        mesh: The triangle mesh.

    Returns:
        The mesh as a coal bounding-volume hierarchy.
    """
    model = coal.BVHModelOBBRSS()
    model.beginModel(len(mesh.faces), len(mesh.vertices))
    model.addVertices(np.asarray(mesh.vertices, dtype=np.float64))
    model.addTriangles(np.asarray(mesh.faces, dtype=np.int64))
    model.endModel()
    return model


def shape_check(
    model: Model,
    shapes: dict[str, coal.BVHModelOBBRSS],
    robot: collision.RobotSpheres,
    pairs: torch.Tensor,
) -> dict[tuple[str, str], str]:
    """Find each frame pair's ignore reason from the collisions of its shapes.

    The shapes are tested at the neutral configuration and at `CONFIGURATIONS` random
    ones. `robot` holds the shapes, so a pair whose spheres are 5 mm apart in a
    configuration is not checked there.

    Args:
        model: The robot.
        shapes: The coal model of each frame's shapes, by frame name.
        robot: Spheres that hold the shapes.
        pairs: (P, 2) sphere pairs of `robot`.

    Returns:
        The reason of each frame pair, keyed by the sorted frame names: "never",
        "always", "neutral", or "" for a kept pair.
    """
    # Each sphere pair's frame pair, as a column into the frame pairs sorted by name.
    names = [model.frame_names[frame] for frame in robot.frame_ids.tolist()]
    keys = sorted({tuple(sorted((names[i], names[j]))) for i, j in pairs.tolist()})
    column = torch.tensor(
        [keys.index(tuple(sorted((names[i], names[j])))) for i, j in pairs.tolist()]
    )

    # Row 0 is the neutral configuration, and `CONFIGURATIONS` random ones follow.
    generator = torch.Generator().manual_seed(SEED)
    q = torch.stack(
        [
            model.q_neutral,
            *(
                model.random_configuration(generator=generator)
                for _ in range(CONFIGURATIONS)
            ),
        ]
    )

    hits = torch.zeros(len(q), len(keys), dtype=torch.bool)
    request = coal.CollisionRequest()
    for start in range(0, len(q), 1000):
        # The distance of each frame pair's closest spheres, in each configuration.
        state = forward_kinematics(model, q[start : start + 1000])
        distance = collision.self_distances(robot, state, pairs=pairs)
        nearest = torch.full((len(distance), len(keys)), math.inf, dtype=distance.dtype)
        nearest = nearest.scatter_reduce(
            1, column.expand_as(distance), distance, "amin"
        )

        # Coal tests the shapes of the frame pairs whose spheres come within 5 mm.
        rotations = state.frame_rotations.numpy()
        translations = state.frame_translations.numpy()

        for row, key in (nearest < 0.005).nonzero().tolist():
            a, b = (model.frame_id(name) for name in keys[key])
            result = coal.CollisionResult()
            coal.collide(
                shapes[keys[key][0]],
                coal.Transform3s(rotations[row, a], translations[row, a]),
                shapes[keys[key][1]],
                coal.Transform3s(rotations[row, b], translations[row, b]),
                request,
                result,
            )
            hits[start + row, key] = result.isCollision()

    # "always" when a pair collides in every random configuration, else "neutral" when
    # it collides at the neutral one, else "never" when it collides in none. Any other
    # pair is kept ("").
    collided = hits[1:].sum(0).tolist()
    return {
        key: "always"
        if count == CONFIGURATIONS
        else "neutral"
        if hits[0, k]
        else "never"
        if count == 0
        else ""
        for k, (key, count) in enumerate(zip(keys, collided, strict=True))
    }


def surface_distance(shape: coal.BVHModelOBBRSS, points: torch.Tensor) -> torch.Tensor:
    """Measure how far each point lies from the surface of a shape.

    Args:
        shape: The shape, placed at the origin.
        points: (M, 3) points.

    Returns:
        (M,) distance of each point.
    """
    # A sphere of radius 1e-9 probes each point.
    probe = coal.Sphere(1e-9)
    request = coal.DistanceRequest()
    origin = coal.Transform3s()
    distances = []

    for point in points.numpy():
        result = coal.DistanceResult()
        placement = coal.Transform3s(np.eye(3), point)
        coal.distance(probe, placement, shape, origin, request, result)
        distances.append(result.min_distance)
    return torch.tensor(distances, dtype=points.dtype)


def swap(body: str) -> str:
    """Exchange the `left_` or `right_` prefix of a body name.

    Args:
        body: A body name.

    Returns:
        The name with its prefix exchanged, or `body` when it has neither prefix.
    """
    side = {"left_": "right_", "right_": "left_"}
    return next(
        (
            side[prefix] + body[len(prefix) :]
            for prefix in side
            if body.startswith(prefix)
        ),
        body,
    )


def fit_body(
    body: str,
    partners: set[str],
    rows: dict[str, list],
    model: Model,
    meshes: dict,
    arguments: argparse.Namespace,
    *,
    sole: bool,
) -> list[list[float]]:
    """Fit the spheres of one body and return their rounded rows.

    The spheres stop short of the partners' shapes and, with `sole`, of the floor.
    With `--mirror`, a right body mirrors the left one in `rows`.

    Args:
        body: Name of the body.
        partners: The bodies whose shapes the spheres stop short of.
        rows: The rows fitted so far, by body name.
        model: The robot.
        meshes: The shapes of each body, by body name.
        arguments: The command-line arguments.
        sole: Keep the spheres within `SOLE` below the body's lowest point.

    Returns:
        One row [x, y, z, radius] per sphere.
    """
    if arguments.mirror and body.startswith("right_"):
        return [[x, -y, z, radius] for x, y, z, radius in rows[swap(body)]]

    # With `--mirror`, a left body is fitted together with its right twin mirrored.
    mesh = meshes[body]
    if arguments.mirror and body.startswith("left_"):
        twin = meshes[swap(body)].copy()
        mirrored = twin.apply_transform(np.diag([1.0, -1, 1, 1]))
        mesh = trimesh.util.concatenate([mesh, mirrored])

    # Each cap bounds the radius of a sphere at given centres. With `sole`, a sphere
    # reaches at most `SOLE` below the lowest point.
    caps = []
    if sole:
        low = float(mesh.bounds[0][2])
        caps.append(lambda centres: centres[:, 2] - low + SOLE)

    # A cap per partner keeps the spheres clear of the partner's shapes.
    neutral = forward_kinematics(model, model.q_neutral)
    for partner in partners:
        # The partner's shapes at the neutral configuration, in this body's frame.
        pose = np.eye(4), np.eye(4)
        for transform, frame in zip(pose, (body, partner), strict=True):
            transform[:3, :3] = neutral.frame_rotations[model.frame_id(frame)].numpy()
            transform[:3, 3] = neutral.frame_translations[model.frame_id(frame)].numpy()
        partner_mesh = meshes[partner].copy().apply_transform(np.linalg.solve(*pose))
        shape = shape_model(partner_mesh)

        # The gap between the shapes of the two bodies.
        gap = coal.DistanceResult()
        coal.distance(
            shape_model(meshes[body]),
            coal.Transform3s(),
            shape,
            coal.Transform3s(),
            coal.DistanceRequest(),
            gap,
        )

        # A sphere reaches `REACH` of the gap, so it keeps the rest clear.
        keep = (1 - REACH) * gap.min_distance
        caps.append(
            lambda centres, shape=shape, keep=keep: (
                surface_distance(shape, centres) - keep
            )
        )

    # The tightest cap bounds each radius.
    cap = (
        (lambda centres: torch.stack([each(centres) for each in caps]).amin(0))
        if caps
        else None
    )
    symmetric = arguments.mirror and not body.startswith(("left_", "right_"))
    count = arguments.count.get(body, arguments.default)
    spheres = fit(mesh, count, arguments.samples, symmetric=symmetric, cap=cap)
    return rounded(*spheres)


def separate(
    rows: dict[str, list],
    ignore: list[tuple[str, str]],
    model: Model,
    meshes: dict,
    arguments: argparse.Namespace,
) -> tuple[collision.RobotSpheres, torch.Tensor, dict[str, set[str]]]:
    """Refit bodies until no kept pair overlaps at the neutral configuration.

    Args:
        rows: The rounded rows of each body, by body name, refitted in place.
        ignore: The frame pairs to ignore.
        model: The robot.
        meshes: The shapes of each body, by body name.
        arguments: The command-line arguments.

    Returns:
        The spheres, the (P, 2) kept sphere pairs and the partners of each fitted
        body.
    """
    neutral = forward_kinematics(model, model.q_neutral)
    partners: dict[str, set[str]] = defaultdict(set)
    refit = set(arguments.sole)

    while True:
        # Refit the bodies with new partners, then check again. The first pass refits
        # the sole bodies. A body's twin is refitted with it.
        for body in meshes:
            if body in refit or swap(body) in refit:
                rows[body] = fit_body(
                    body,
                    partners[body],
                    rows,
                    model,
                    meshes,
                    arguments,
                    sole=body in arguments.sole,
                )

        # The kept pairs and their distance at the neutral configuration.
        robot = spheres_of(model, rows)
        kept = collision.self_collision_pairs(model, robot, ignore=ignore)
        names = [model.frame_names[frame] for frame in robot.frame_ids.tolist()]
        distance = collision.self_distances(robot, neutral, pairs=kept).tolist()

        # Each body of an overlapping pair gets the other as a new partner.
        refit = set()
        for (i, j), value in zip(kept.tolist(), distance, strict=True):
            for body, partner in (
                ((names[i], names[j]), (names[j], names[i])) if value < 0 else ()
            ):
                # Where `--mirror` fits the left body, a right body's pair goes to it.
                fitted, other = (
                    (swap(body), swap(partner))
                    if arguments.mirror and body.startswith("right_")
                    else (body, partner)
                )

                if other not in partners[fitted]:
                    partners[fitted].add(other)
                    refit.add(fitted)

        if not refit:
            break

    # The caps leave some overlap (a sphere bulging beside the gap, the radius
    # rounding), so both radii give up half of it. A sphere's owner is the row it
    # comes from, and with `--mirror` the left twin owns a right body's sphere.
    owners = [
        (swap(body) if arguments.mirror and body.startswith("right_") else body, k)
        for body, entries in rows.items()
        for k in range(len(entries))
    ]

    while min(distance, default=0) < 0:
        for (i, j), overlap in zip(kept.tolist(), distance, strict=True):
            for body, k in (owners[i], owners[j]) if overlap < 0 else ():
                rows[body][k][3] = min(
                    rows[body][k][3],
                    math.floor((rows[body][k][3] + overlap / 2) * 1e4) / 1e4,
                )

        # With `--mirror`, the right bodies mirror the shrunk left ones again.
        for body in meshes:
            if arguments.mirror and body.startswith("right_"):
                rows[body] = fit_body(
                    body, set(), rows, model, meshes, arguments, sole=False
                )
        robot = spheres_of(model, rows)
        distance = collision.self_distances(robot, neutral, pairs=kept).tolist()
    return robot, kept, partners


def spheres_of(model: Model, rows: dict[str, list]) -> collision.RobotSpheres:
    """Build the robot spheres of rounded rows.

    Args:
        model: The robot.
        rows: The rows [x, y, z, radius] of each frame, by frame name.

    Returns:
        The spheres on `model`.
    """
    frames = {
        frame: [(row[:3], row[3]) for row in entries] for frame, entries in rows.items()
    }
    return collision.RobotSpheres.from_frames(model, frames)


def main() -> int:
    """Fit the spheres, check the pairs, print the report and write the file.

    Returns:
        The exit code, 0.
    """
    # The first line of the module docstring is the `--help` description.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "description", help="a URDF or MJCF file, or a robot_descriptions module name"
    )

    parser.add_argument("output", type=Path)

    parser.add_argument(
        "--default", type=int, default=2, help="spheres per body not named by --count"
    )

    parser.add_argument(
        "--count",
        action="append",
        default=[],
        metavar="BODY=N",
        help="spheres of one body; 0 skips",
    )

    parser.add_argument(
        "--visual",
        action="append",
        default=[],
        metavar="BODY",
        help="fit BODY's display shapes",
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
        help="fit each left_ body with its right_ twin mirrored (y to -y), the right "
        "body gets the mirror image, and every other body is symmetric about y = 0",
    )

    parser.add_argument(
        "--sole",
        action="append",
        default=[],
        metavar="BODY",
        help="BODY stands on the floor",
    )

    parser.add_argument(
        "--samples", type=int, default=4000, help="surface points per body for the fit"
    )

    parser.add_argument(
        "--source",
        default="",
        help="where the description comes from, stored in the file",
    )

    # Each --count item is BODY=N.
    arguments = parser.parse_args()
    arguments.count = {
        body: int(count)
        for body, count in (item.split("=") for item in arguments.count)
    }

    # A description without a suffix names a robot_descriptions module.
    description = Path(arguments.description)
    if not description.suffix:
        module = importlib.import_module(f"robot_descriptions.{arguments.description}")
        description = Path(module.URDF_PATH)
    model = io.load(description, dtype=torch.float64)
    geometry = io.load_geometry(description, model)

    # The shapes of each body after the first that has shapes and a count above 0.
    meshes = {
        body: mesh
        for body in model.body_names[1:]
        if arguments.count.get(body, arguments.default) > 0
        and (
            mesh := body_mesh(
                geometry,
                model.body_id(body),
                description.parent,
                visual=body in arguments.visual,
            )
        )
    }

    # Spheres that hold the shapes, so that shape_check may skip the pairs whose
    # spheres are apart.
    rows: dict[str, list] = {}
    for body in meshes:
        rows[body] = fit_body(body, set(), rows, model, meshes, arguments, sole=False)
    robot = spheres_of(model, rows)
    pairs = collision.self_collision_pairs(model, robot)
    shapes = {body: shape_model(mesh) for body, mesh in meshes.items()}
    reasons = shape_check(model, shapes, robot, pairs)

    # With `--mirror`, a pair and its mirror image share a reason: "neutral" if either
    # is, else kept ("") unless both agree.
    if arguments.mirror:
        twins = {
            key: reasons[tuple(sorted(swap(name) for name in key))] for key in reasons
        }

        reasons = {
            key: "neutral"
            if "neutral" in (reason, twins[key])
            else reason
            if reason == twins[key]
            else ""
            for key, reason in reasons.items()
        }

    # Refit the bodies whose kept pairs overlap at the neutral configuration.
    ignored = [key for key, reason in reasons.items() if reason]
    robot, kept, partners = separate(rows, ignored, model, meshes, arguments)

    # The report: one row per body, then the totals.
    out = sys.stdout
    out.write(
        f"{'body':28s} {'spheres':>7s} {'gap mm':>7s} {'over mean':>9s} "
        f"{'over max':>8s}  stops short of\n"
    )
    for body, entries in rows.items():
        gap, mean, worst = measure(
            meshes[body], torch.tensor(entries, dtype=torch.float64), arguments.samples
        )

        # With `--mirror`, a right body stops short of its left twin's partners, sides
        # swapped.
        stops_short = (
            partners[body] | {swap(partner) for partner in partners[swap(body)]}
            if arguments.mirror
            else partners[body]
        )
        stops = ", ".join(sorted(stops_short))
        out.write(
            f"{body:28s} {len(entries):7d} {1e3 * gap:7.2f} {1e3 * mean:9.1f} "
            f"{1e3 * worst:8.1f}  {stops}\n"
        )

    # The totals: ignored frame pairs by reason, and the closest kept pair.
    tally = {
        reason: sum(value == reason for value in reasons.values())
        for reason in ("never", "always", "neutral")
    }
    neutral = forward_kinematics(model, model.q_neutral)
    distance = collision.self_distances(robot, neutral, pairs=kept)

    out.write(
        f"{len(rows)} bodies, {robot.frame_ids.shape[0]} spheres, "
        f"{kept.shape[0]} of {pairs.shape[0]} sphere pairs kept; "
        f"ignored frame pairs {tally}; "
        f"closest kept pair at neutral {1e3 * float(distance.min()):.2f} mm\n"
    )

    # The file records the call that wrote it.
    command = (
        "uv run --extra meshes --extra demos --group test-oracles "
        "python tools/fit_spheres.py"
    )

    # The ignore list holds the frame pairs that have a reason, sorted by name.
    ignore = [[*key, reason] for key, reason in sorted(reasons.items()) if reason]
    write(
        arguments.output,
        source=arguments.source,
        command=f"{command} {shlex.join(sys.argv[1:])}",
        spheres=rows,
        ignore=ignore,
    )
    return 0


def write(
    path: Path,
    *,
    source: str,
    command: str,
    spheres: dict[str, list],
    ignore: list[list[str]],
) -> None:
    """Write the sphere file with one sphere per line.

    A change to the spheres then reads as a line diff.

    Args:
        path: The file to write.
        source: Where the description comes from.
        command: The call that wrote the file.
        spheres: The rows [x, y, z, radius] of each frame, by frame name.
        ignore: The ignored frame pairs, each as [frame, frame, reason].
    """
    frames = ",\n".join(
        f"    {json.dumps(frame)}: [\n"
        + ",\n".join(f"      {json.dumps(row)}" for row in rows)
        + "\n    ]"
        for frame, rows in spheres.items()
    )
    pairs = ",\n".join(f"    {json.dumps(entry)}" for entry in ignore)

    # The rule of the shape check, recorded in the file.
    check = (
        "coal on the fitted shapes at the neutral configuration and at "
        f"{CONFIGURATIONS} random configurations within the joint limits "
        f"(torch generator seed {SEED}): an ignored pair collides in none of them "
        "(never), in all the random ones (always) or at the neutral one (neutral)"
    )

    path.write_text(
        f'{{\n  "source": {json.dumps(source)},\n'
        f'  "command": {json.dumps(command)},\n'
        f'  "shape_check": {json.dumps(check)},\n'
        f'  "spheres": {{\n{frames}\n  }},\n'
        f'  "ignore": [\n{pairs}\n  ]\n}}\n'
    )


if __name__ == "__main__":
    sys.exit(main())
