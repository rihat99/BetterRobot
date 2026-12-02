"""Sphere distances, robot spheres and collision terms."""

import pytest
import torch

import better_robot as br
from better_robot import collision, optim, terms
from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.kinematics import forward_kinematics
from better_robot.lie import so3
from tests.support.robots import g1_urdf, panda_urdf

DT = torch.float64


@pytest.fixture(scope="module")
def panda():
    """The Panda in float64, loaded once per module."""
    return br.load(panda_urdf(), dtype=DT)


def _randn(*shape, seed=0):
    """Draw a seeded standard normal float64 tensor of the given shape."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=DT)


def test_closed_form_cases():
    """Each distance function gives its closed-form value on a simple case."""
    zero = torch.zeros(3, dtype=DT)
    one = torch.tensor([1.0, 0.0, 0.0], dtype=DT)
    r = torch.tensor(0.3, dtype=DT)

    assert float(
        collision.sphere_sphere(zero, r, center_b=2 * one, radius_b=r)
    ) == pytest.approx(1.4)
    assert float(
        collision.sphere_sphere(zero, r, center_b=0.5 * one, radius_b=r)
    ) == pytest.approx(-0.1)  # penetration

    up = torch.tensor([0.0, 0.0, 1.0], dtype=DT)
    assert float(
        collision.sphere_halfspace(up, r, normal=up, offset=0.2)
    ) == pytest.approx(0.5)
    assert float(
        collision.sphere_capsule(up, r, start=-one, end=one, capsule_radius=r)
    ) == pytest.approx(0.4)
    assert float(
        collision.sphere_capsule(up, r, start=one, end=one, capsule_radius=r)
    ) == pytest.approx(2**0.5 - 0.6)  # zero length

    box = collision.sphere_box(
        2 * up,
        r,
        box_center=zero,
        box_rotation=torch.eye(3, dtype=DT),
        half_extents=torch.ones(3, dtype=DT),
    )
    assert float(box) == pytest.approx(0.7)


def test_capsule_matches_brute_force():
    """Sphere-capsule distances match a dense sampling of each segment."""
    center = _randn(64, 3, seed=1)
    start = _randn(64, 3, seed=2)
    end = _randn(64, 3, seed=3)
    end[:8] = start[:8]  # degenerate capsules
    radius = 0.5 * _randn(64, seed=4).abs()
    capsule_radius = 0.5 * _randn(64, seed=5).abs()

    # The nearest of 20001 points along each segment.
    t = torch.linspace(0, 1, 20001, dtype=DT)[:, None, None]
    brute = (
        (center - (start + t * (end - start))).norm(dim=-1).amin(0)
        - radius
        - capsule_radius
    )
    assert (brute < 0).any()

    assert torch.allclose(
        collision.sphere_capsule(
            center, radius, start=start, end=end, capsule_radius=capsule_radius
        ),
        brute,
        atol=1e-6,
    )


def test_box_matches_closest_point():
    """Sphere-box distances match the closest point of each rotated box."""
    rotation = torch.linalg.qr(_randn(32, 3, 3, seed=6))[0]
    box_center = _randn(32, 3, seed=7)
    half = 0.2 + _randn(32, 3, seed=8).abs()
    center = box_center + 1.5 * _randn(32, 3, seed=9)

    # The distance in the box frame, outside or inside the box.
    local = ((center - box_center)[:, None, :] @ rotation)[:, 0]
    outside = (local - torch.maximum(torch.minimum(local, half), -half)).norm(dim=-1)
    inside = -(half - local.abs()).amin(-1)
    expected = torch.where((local.abs() <= half).all(-1), inside, outside) - 0.1
    assert (expected < -0.1).any() and (expected > 0).any()

    radius = torch.full((32,), 0.1, dtype=DT)
    assert torch.allclose(
        collision.sphere_box(
            center,
            radius,
            box_center=box_center,
            box_rotation=rotation,
            half_extents=half,
        ),
        expected,
        atol=1e-10,
    )


def test_gradients_finite_at_contact():
    """Each distance has a finite gradient where its shapes touch."""
    r = torch.tensor(0.5, dtype=DT)
    center = torch.tensor([1.0, 0.0, 0.0], dtype=DT, requires_grad=True)
    origin = torch.zeros(3, dtype=DT)
    distances = [
        collision.sphere_sphere(center, r, center_b=origin, radius_b=r),
        collision.sphere_capsule(
            center, r, start=center.detach(), end=center.detach(), capsule_radius=r
        ),  # centre on the segment
        collision.sphere_box(
            center,
            r,
            box_center=origin,
            box_rotation=torch.eye(3, dtype=DT),
            half_extents=torch.full((3,), 0.5, dtype=DT),
        ),
    ]

    for distance in distances:
        (grad,) = torch.autograd.grad(distance, center)
        assert torch.isfinite(grad).all()


def test_sdf_lookup_matches_analytic_sphere():
    """The SDF lookup matches the analytic sphere and clamps outside the grid."""
    # A grid of the signed distance to a ball of radius 0.3.
    voxel = 0.02
    origin = torch.full((3,), -1.0, dtype=DT)
    ball = torch.tensor([0.1, -0.2, 0.05], dtype=DT)
    axis = origin[0] + voxel * torch.arange(101, dtype=DT)
    points = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    grid = (points - ball).norm(dim=-1) - 0.3

    center = 0.8 * torch.tanh(_randn(400, 3, seed=11))
    radius = torch.full((400,), 0.05, dtype=DT)
    # The field has a cone tip at the ball centre.
    center = center[(center - ball).norm(dim=-1) > 0.1]
    expected = collision.sphere_sphere(
        center, radius, center_b=ball, radius_b=torch.tensor(0.3, dtype=DT)
    )
    assert torch.allclose(
        collision.sphere_sdf(
            center, radius, grid=grid, origin=origin, voxel_size=voxel
        ),
        expected,
        atol=2e-3,
    )

    far = torch.tensor([5.0, 0.0, 0.0], dtype=DT)  # clamped to the face x = 1
    clamped = collision.sphere_sdf(
        far, torch.tensor(0.0, dtype=DT), grid=grid, origin=origin, voxel_size=voxel
    )
    assert float(clamped) == pytest.approx(
        float((torch.tensor([1.0, 0, 0], dtype=DT) - ball).norm() - 0.3), abs=1e-3
    )


def _spheres(model):
    """Build one sphere on each of four Panda frames."""
    return collision.RobotSpheres.from_frames(
        model,
        {
            "panda_link3": [((0.0, 0.0, 0.0), 0.08)],
            "panda_link5": [((0.0, 0.05, -0.1), 0.07)],
            "panda_hand": [((0.0, 0.0, 0.05), 0.06)],
            "panda_link4": [((0.05, 0.0, 0.0), 0.07)],
        },
    )


def test_centers_match_manual_fk_and_pairs(panda):
    """Sphere centres match a manual FK, and pairs skip parent-child frames."""
    spheres = _spheres(panda)
    generator = torch.Generator().manual_seed(0)
    q = panda.lower_position_limit + torch.rand(
        5, panda.nq, dtype=DT, generator=generator
    ) * (panda.upper_position_limit - panda.lower_position_limit)
    state = forward_kinematics(panda, q)
    centers = spheres.centers(state)
    for s, frame in enumerate(spheres.frame_ids.tolist()):
        transform = state.frame_transforms[:, frame]
        manual = transform[..., :3] @ spheres.offsets[s] + transform[..., 3]
        assert torch.allclose(centers[:, s], manual)

    # Spheres: 0 link3, 1 link5, 2 hand, 3 link4. link3-link4 and link4-link5 are parent
    # and child.
    pairs = collision.self_collision_pairs(panda, spheres)
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2], [2, 3]]
    expected = collision.sphere_sphere(
        centers[:, 0],
        spheres.radii[0],
        center_b=centers[:, 2],
        radius_b=spheres.radii[2],
    )
    assert torch.allclose(
        collision.self_distances(spheres, state, pairs=pairs)[:, 1], expected
    )


def test_from_frames_agree(panda):
    """Spheres and capsules take a frame by name or id alike.

    Spheres and capsules resolve a frame name and its id to one frame and reject the
    same bad frames.
    """
    name = "panda_hand"
    frame = panda.frame_id(name)
    sphere = ((0.0, 0.0, 0.0), 0.05)
    capsule = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.1), 0.05)

    for build, entry in (
        (collision.RobotSpheres.from_frames, sphere),
        (collision.RobotCapsules.from_frames, capsule),
    ):
        assert build(panda, {name: [entry], frame: [entry]}).frame_ids.tolist() == [
            frame,
            frame,
        ]
        for bad, error in (
            (panda.nframes, ArgumentError),
            (-1, ArgumentError),
            ("no_such_frame", UnknownNameError),
        ):
            with pytest.raises(error):
                build(panda, {bad: [entry]})


def test_pairs_ignore_fixed_joints(panda):
    """Frames joined by fixed joints count as one body when pairs are formed."""
    # link7 -> link8 -> hand are joined by fixed joints (one rigid body). hand -> finger
    # is one moving joint.
    spheres = collision.RobotSpheres.from_frames(
        panda,
        {
            "panda_link7": [((0.0, 0.0, 0.0), 0.05)],
            "panda_hand": [((0.0, 0.0, 0.05), 0.05)],
            "panda_leftfinger": [((0.0, 0.0, 0.02), 0.02)],
            "panda_link5": [((0.0, 0.0, 0.0), 0.05)],
        },
    )
    assert collision.self_collision_pairs(panda, spheres).tolist() == [
        [0, 3],
        [1, 3],
        [2, 3],
    ]


def test_terms_pass_check_jacobian(panda):
    """The world and self clearance terms pass `check_jacobian`."""
    spheres = _spheres(panda)
    obstacle = torch.tensor([0.3, 0.0, 0.5], dtype=DT)
    size = torch.tensor(0.1, dtype=DT)

    def to_obstacle(centers, radii):
        """Return the distance of each sphere to the obstacle sphere."""
        return collision.sphere_sphere(centers, radii, center_b=obstacle, radius_b=size)

    q = 0.3 * _randn(1, 6, panda.nq, seed=10)
    problem = optim.Problem(
        {"q": q}, manifolds={"q": terms.RobotManifold(panda)}, time=("q",)
    )
    problem.cached(terms.kinematic_state(panda), name="state")

    world = terms.sphere_clearance(spheres, to_obstacle, margin=2.0)
    assert world.fn(forward_kinematics(panda, q)).shape == (1, 6, 4)
    problem.residual("world", world, window=1)

    pairs = collision.self_collision_pairs(panda, spheres)
    problem.residual(
        "self", terms.self_clearance(spheres, pairs=pairs, margin=2.0), window=1
    )
    errors = optim.check_jacobian(problem)
    assert errors["world"] < 1e-9 and errors["self"] < 1e-9


def test_clearance_jacobians_cover_every_shape_and_the_closest_pairs(panda):
    """The analytic clearance Jacobians equal autodiff for every shipped shape.

    The analytic clearance Jacobians (a pullback of `distance_fn` times
    `point_jacobian`) equal autodiff for every shipped shape, `K` obstacles per sphere
    and the unhinged inequality. `closest=k` keeps the k nearest pairs, or
    sphere-obstacle distances, rows and Jacobian alike.
    """
    spheres = _spheres(panda)
    center = torch.tensor([0.3, 0.0, 0.5], dtype=DT)
    size = torch.tensor(0.1, dtype=DT)
    rotation = torch.linalg.qr(_randn(3, 3, seed=12))[0]
    grid = 0.2 * _randn(10, 10, 10, seed=13)

    # Every shipped shape, and two walls as K = 2 obstacles per sphere.
    shapes = {
        "sphere": lambda c, r: collision.sphere_sphere(
            c, r, center_b=center, radius_b=size
        ),
        "halfspace": lambda c, r: collision.sphere_halfspace(
            c, r, normal=torch.eye(3, dtype=DT)[2], offset=0.3
        ),
        "box": lambda c, r: collision.sphere_box(
            c,
            r,
            box_center=center,
            box_rotation=rotation,
            half_extents=torch.tensor([0.1, 0.2, 0.3], dtype=DT),
        ),
        "capsule": lambda c, r: collision.sphere_capsule(
            c, r, start=center, end=center + 0.2, capsule_radius=size
        ),
        "sdf": lambda c, r: collision.sphere_sdf(
            c,
            r,
            grid=grid,
            origin=torch.tensor([-0.5, -0.5, 0.0], dtype=DT),
            voxel_size=0.12,
        ),
        "walls": lambda c, r: (
            torch.stack((c[..., 0] + 0.1, 0.3 - c[..., 0]), -1) - r[..., None]
        ),  # K = 2
    }

    # Each shape as a hinged and an unhinged term, then the self and closest terms.
    q = terms.random_start(
        panda,
        panda.q_neutral.expand(16, -1),
        generator=torch.Generator().manual_seed(14),
    )
    problem = optim.Problem({"q": q}, manifolds={"q": terms.RobotManifold(panda)})
    problem.cached(terms.kinematic_state(panda), name="state")
    for name, shape in shapes.items():
        problem.residual(name, terms.sphere_clearance(spheres, shape, margin=0.1))
        problem.residual(
            f"{name}/inequality",
            terms.sphere_clearance(spheres, shape, margin=0.1, hinge=False),
        )
    pairs = collision.self_collision_pairs(panda, spheres)
    problem.residual("self", terms.self_clearance(spheres, pairs=pairs, margin=0.3))
    problem.residual(
        "closest", terms.self_clearance(spheres, pairs=pairs, margin=0.3, closest=2)
    )
    walls = terms.sphere_clearance(
        spheres, shapes["walls"], margin=0.1, hinge=False, closest=3
    )
    problem.residual("walls/closest", walls)

    residuals = problem.residuals()
    assert residuals["walls"].shape == (16, 8) and residuals["closest"].shape == (16, 2)
    torch.testing.assert_close(
        residuals["closest"], residuals["self"].topk(2).values, rtol=0, atol=0
    )
    torch.testing.assert_close(
        residuals["walls/closest"],
        residuals["walls/inequality"].topk(3).values,
        rtol=0,
        atol=0,
    )
    assert all(bool((value > 0).any()) for value in residuals.values())

    errors = optim.check_jacobian(problem)
    assert max(errors.values()) < 1e-12, errors


def test_self_clearance_takes_a_margin_per_pair(panda):
    """A (P,) margin gives each pair its own margin.

    The rows are `margin - distance` pair by pair. The `closest` ones are those with the
    least room, not the nearest. The analytic Jacobians match autodiff in both forms,
    and a margin that is the same for every pair equals the number bitwise.
    """
    spheres = _spheres(panda)
    pairs = collision.self_collision_pairs(panda, spheres)
    q = terms.random_start(
        panda,
        panda.q_neutral.expand(16, -1),
        generator=torch.Generator().manual_seed(14),
    )
    distance = collision.self_distances(
        spheres, forward_kinematics(panda, q), pairs=pairs
    )
    margins = torch.linspace(0.05, 0.6, pairs.shape[0], dtype=DT)

    problem = optim.Problem({"q": q}, manifolds={"q": terms.RobotManifold(panda)})
    problem.cached(terms.kinematic_state(panda), name="state")

    # Unhinged rows, the closest of them, and hinged rows.
    problem.residual(
        "rows", terms.self_clearance(spheres, pairs=pairs, margin=margins, hinge=False)
    )
    problem.residual(
        "closest",
        terms.self_clearance(
            spheres, pairs=pairs, margin=margins, hinge=False, closest=2
        ),
    )
    problem.residual(
        "hinged", terms.self_clearance(spheres, pairs=pairs, margin=margins, closest=3)
    )

    # One margin as a number and as a tensor of equal entries.
    problem.residual(
        "number", terms.self_clearance(spheres, pairs=pairs, margin=0.3, closest=2)
    )
    problem.residual(
        "same",
        terms.self_clearance(
            spheres, pairs=pairs, margin=torch.full_like(margins, 0.3), closest=2
        ),
    )

    residuals = problem.residuals()
    torch.testing.assert_close(
        residuals["rows"], margins - distance, rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        residuals["closest"], residuals["rows"].topk(2).values, rtol=0, atol=0
    )
    assert not torch.equal(
        residuals["rows"].topk(2).indices, distance.topk(2, largest=False).indices
    )
    torch.testing.assert_close(residuals["same"], residuals["number"], rtol=0, atol=0)
    assert bool((residuals["hinged"] > 0).any())

    errors = optim.check_jacobian(problem)
    assert max(errors.values()) < 1e-12, errors
    with pytest.raises(ShapeError):
        terms.self_clearance(spheres, pairs=pairs, margin=margins[:-1])


def test_a_new_obstacle_shape_is_only_a_function(panda):
    """Shapes the library does not ship plug in as distance functions.

    This is C-EXT-8. The shapes are a floor and two walls, as distance functions
    returning (B..., S) or (B..., S, K). `sphere_clearance` and the solver take them
    unchanged.
    """
    spheres = _spheres(panda)

    def above_floor(centers, radii):
        """Map (B..., S, 3) centres and (S,) radii to (B..., S) floor clearances."""
        return centers[..., 2] - radii

    def between_walls(centers, radii):
        """Map (B..., S, 3) centres and (S,) radii to (B..., S, 2) wall clearances.

        The walls are x = -1 and x = 1.
        """
        return (
            torch.stack((centers[..., 0] + 1.0, 1.0 - centers[..., 0]), -1)
            - radii[..., None]
        )

    problem = optim.Problem(
        {"q": 0.3 * _randn(2, panda.nq, seed=11)},
        manifolds={"q": terms.RobotManifold(panda)},
    )
    problem.cached(terms.kinematic_state(panda), name="state")
    problem.residual("floor", terms.sphere_clearance(spheres, above_floor, margin=2.0))
    problem.residual(
        "walls", terms.sphere_clearance(spheres, between_walls, margin=2.0)
    )

    residuals, count = problem.residuals(), spheres.radii.shape[0]
    assert residuals["floor"].shape == (2, count) and residuals["walls"].shape == (
        2,
        2 * count,
    )

    normal, _ = problem.linearize()
    assert torch.isfinite(normal.solve(damping=1e-3)).all()


class _Floor(torch.autograd.Function):
    """The height z - 0.3 of each centre, as an old-style `autograd.Function`.

    It has no `setup_context`, so `torch.func` refuses it.
    """

    @staticmethod
    def forward(ctx, centers):
        return centers[..., 2] - 0.3

    @staticmethod
    def backward(ctx, grad):
        return torch.stack((0 * grad, 0 * grad, grad), -1)


def test_a_distance_fn_torch_func_cannot_transform_takes_the_autodiff_route(panda):
    """A `distance_fn` that `torch.func` cannot transform uses autodiff.

    This is C-EXT-8. A `distance_fn` outside the analytic Jacobian's requirements, here
    an old-style `torch.autograd.Function`, registers as
    `optim.TermFn(fn=term.fn, reads=term.reads)`. Autodiff gives the normal equations
    the analytic route gives for the same distance written in torch.
    """
    spheres = _spheres(panda)
    q = terms.random_start(
        panda,
        panda.q_neutral.expand(4, -1),
        generator=torch.Generator().manual_seed(15),
    )

    def linearized(term):
        """Return the normal equations of a problem with the one term."""
        problem = optim.Problem({"q": q}, manifolds={"q": terms.RobotManifold(panda)})
        problem.cached(terms.kinematic_state(panda), name="state")
        problem.residual("floor", term)
        return problem.linearize()[0]

    custom = terms.sphere_clearance(
        spheres, lambda c, r: _Floor.apply(c) - r, margin=1.0
    )
    autodiff = linearized(optim.TermFn(fn=custom.fn, reads=custom.reads))
    analytic = linearized(
        terms.sphere_clearance(spheres, lambda c, r: c[..., 2] - 0.3 - r, margin=1.0)
    )

    assert bool((analytic.g != 0).any())
    torch.testing.assert_close(autodiff.H, analytic.H, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(autodiff.g, analytic.g, rtol=1e-12, atol=1e-12)


def test_a_per_knot_jacobian_on_a_time_variable_needs_window_1(panda):
    """A per-knot term on a time variable needs `window=1`.

    A term whose analytic Jacobian is per knot (the clearance terms, `frame_pose`) on a
    time variable registered without `window=` fails at linearisation with a
    `ShapeError` naming `window=1`, not torch's reshape error.
    """
    spheres = _spheres(panda)
    q = terms.random_start(
        panda,
        panda.q_neutral.expand(2, -1),
        generator=torch.Generator().manual_seed(16),
    )
    path = q[:, None].expand(2, 3, -1).clone()
    path_state = forward_kinematics(panda, path)
    goal = path_state.frame_poses[..., panda.frame_id("panda_hand"), :]

    per_knot = (
        terms.sphere_clearance(spheres, lambda c, r: c[..., 2] - r, margin=1.0),
        terms.self_clearance(
            spheres, pairs=collision.self_collision_pairs(panda, spheres), margin=1.0
        ),
        terms.frame_pose(panda, frame="panda_hand", target="goal"),
    )

    for term in per_knot:
        problem = optim.Problem(
            {"q": path},
            manifolds={"q": terms.RobotManifold(panda)},
            time=("q",),
            data={"goal": goal},
        )
        problem.cached(terms.kinematic_state(panda), name="state")
        problem.residual("term", term)
        with pytest.raises(ShapeError, match="window=1"):
            problem.linearize()


def test_pairs_ignore_frame_pairs(panda):
    """Ignored frame pairs give no pair, and an unknown name raises."""
    spheres = _spheres(panda)  # 0 link3, 1 link5, 2 hand, 3 link4
    ignore = [
        ("panda_hand", "panda_link3"),
        (panda.frame_id("panda_link5"), "panda_hand"),
    ]
    assert collision.self_collision_pairs(panda, spheres, ignore=ignore).tolist() == [
        [0, 1],
        [2, 3],
    ]

    with pytest.raises(br.exceptions.UnknownNameError):
        collision.self_collision_pairs(
            panda, spheres, ignore=[("no_such_frame", "panda_hand")]
        )


def test_spheres_to_and_batched_offsets(panda):
    """`to` casts the tables, and each sample of batched offsets poses its own."""
    spheres = _spheres(panda)
    moved = spheres.to(dtype=torch.float32)
    assert (
        moved.offsets.dtype == moved.radii.dtype == torch.float32
        and moved.frame_ids.dtype == torch.long
    )
    assert spheres.to(device="cpu", dtype=DT).offsets.dtype == DT

    # Per-sample offsets (B, S, 3) broadcast against a (B,) state: sample b uses its own
    # offsets.
    q = 0.3 * _randn(2, panda.nq, seed=3)
    state = forward_kinematics(panda, q)
    offsets = torch.stack([spheres.offsets, spheres.offsets + 0.1])
    batched = collision.RobotSpheres(
        frame_ids=spheres.frame_ids, offsets=offsets, radii=spheres.radii
    )

    centers = batched.centers(state)
    assert centers.shape == (2, 4, 3)
    for b in range(2):
        single = collision.RobotSpheres(
            frame_ids=spheres.frame_ids, offsets=offsets[b], radii=spheres.radii
        )
        assert torch.allclose(centers[b], single.centers(state)[b])

    pairs = collision.self_collision_pairs(panda, spheres)
    assert collision.self_distances(batched, state, pairs=pairs).shape == (
        2,
        pairs.shape[0],
    )


def _segment_distance_brute(start_a, end_a, start_b, end_b):
    """Return the distance between segments a and b by brute force."""
    # Sample segment a densely and project every sample onto segment b exactly.
    samples = torch.linspace(0, 1, 20001, dtype=DT)[:, None, None]
    points = start_a + samples * (end_a - start_a)
    axis = end_b - start_b
    along = ((points - start_b) * axis).sum(-1)
    length_squared = axis.square().sum(-1).clamp_min(1e-300)
    t = (along / length_squared).clamp(0, 1)
    return (points - start_b - t[..., None] * axis).norm(dim=-1).amin(0)


def _capsule_pairs():
    """Draw 64 seeded segment pairs whose first 9 are special cases."""
    start_a, end_a, start_b, end_b = (
        _randn(64, 3, seed=seed) for seed in (20, 21, 22, 23)
    )
    x = torch.tensor([1.0, 0, 0], dtype=DT)
    y = torch.tensor([0, 1.0, 0], dtype=DT)

    # Parallel, antiparallel, collinear overlapping / apart, nearly parallel, crossing,
    # points.
    special = [
        (0 * x, x, 0.3 * x + 0.5 * y, 1.8 * x + 0.5 * y),
        (0 * x, x, 1.8 * x + 0.5 * y, 0.3 * x + 0.5 * y),
        (0 * x, x, 0.5 * x, 2 * x),
        (0 * x, x, 3 * x, 2 * x),
        (0 * x, x, 0.2 * y - x, 0.2 * y + 2 * x + 1e-7 * y),
        (-x, x, -y, y),
        (0.2 * y, 0.2 * y, -x, x),
        (-x, x, 0.3 * y + 2 * x, 0.3 * y + 2 * x),
        (0.2 * y, 0.2 * y, x, x),
    ]
    for k, segments in enumerate(special):
        for tensor, value in zip((start_a, end_a, start_b, end_b), segments):
            tensor[k] = value
    return start_a, end_a, start_b, end_b


def test_capsule_capsule_matches_brute_force():
    """Capsule distances match brute force and the special cases."""
    start_a, end_a, start_b, end_b = _capsule_pairs()
    radius_a = 0.3 * _randn(64, seed=24).abs()
    radius_b = 0.3 * _randn(64, seed=25).abs()

    expected = (
        _segment_distance_brute(start_a, end_a, start_b, end_b) - radius_a - radius_b
    )
    distance = collision.capsule_capsule(
        start_a,
        end_a,
        radius_a=radius_a,
        start_b=start_b,
        end_b=end_b,
        radius_b=radius_b,
    )
    assert (expected < 0).any() and (expected > 0).any()
    assert torch.allclose(distance, expected, atol=1e-6)

    closed_form = torch.tensor(
        [0.5, 0.5, 0, 1, 0.2, 0, 0.2, 1.09**0.5, 1.04**0.5], dtype=DT
    )
    assert torch.allclose(
        distance[:9] + radius_a[:9] + radius_b[:9], closed_form, atol=1e-6
    )


def test_capsule_capsule_gradients():
    """Capsule gradients pass gradcheck, and jacrev agrees with jacfwd."""
    start_a, end_a, start_b, end_b = _capsule_pairs()
    radius = torch.tensor(0.1, dtype=DT)

    def distance(*points):
        """Return the capsule distance of the four end points."""
        return collision.capsule_capsule(
            points[0],
            points[1],
            radius_a=radius,
            start_b=points[2],
            end_b=points[3],
            radius_b=radius,
        )

    random = tuple(
        p[9:17].clone().requires_grad_() for p in (start_a, end_a, start_b, end_b)
    )
    # The closest points are unique on random segments.
    assert torch.autograd.gradcheck(distance, random)

    jacobians = (
        torch.func.jacrev(distance, argnums=(0, 1, 2, 3))(*random),
        torch.func.jacfwd(distance, argnums=(0, 1, 2, 3))(*random),
    )
    assert all(torch.allclose(reverse, forward) for reverse, forward in zip(*jacobians))

    # Parallel, crossing, points.
    special = tuple(
        p.clone().requires_grad_() for p in (start_a, end_a, start_b, end_b)
    )
    assert all(
        torch.isfinite(grad).all()
        for grad in torch.autograd.grad(distance(*special).sum(), special)
    )


def test_capsule_capsule_second_derivatives_match_the_closed_form():
    """The capsule Hessian matches the closed form of two lines.

    The closest-point parameters were detached, which keeps the gradient exact but drops
    their motion from the second derivative: the Hessian was off by up to 3.3 on random
    segments. Oracle: segments built so that both closest points are interior, where the
    distance is that of the two lines,
    `|(a × b) · (start_b - start_a)| / |a × b|`, and its autograd Hessian in float64
    (atol 1e-9).
    """
    generator = torch.Generator().manual_seed(26)
    radius = torch.tensor(0.1, dtype=DT)

    def distance(points: torch.Tensor) -> torch.Tensor:
        """Return the capsule distance of the (12,) end points."""
        return collision.capsule_capsule(
            points[0:3],
            points[3:6],
            radius_a=radius,
            start_b=points[6:9],
            end_b=points[9:12],
            radius_b=radius,
        )

    def lines(points: torch.Tensor) -> torch.Tensor:
        """Return the distance of the two lines, less both radii."""
        normal = torch.linalg.cross(
            points[3:6] - points[0:3], points[9:12] - points[6:9]
        )
        return (
            normal * (points[6:9] - points[0:3])
        ).sum().abs() / normal.norm() - 2 * radius

    for _ in range(8):
        # Two segments whose closest points are interior, `gap` apart.
        a, b, closest = torch.randn(3, 3, generator=generator, dtype=DT)
        # The lines' closest points are this far apart.
        gap = 0.3 + torch.rand((), generator=generator, dtype=DT)
        # Where they sit on the segments.
        s, t = 0.2 + 0.6 * torch.rand(2, generator=generator, dtype=DT)
        common_normal = torch.linalg.cross(a, b)
        other = closest + gap * torch.nn.functional.normalize(common_normal, dim=0)
        points = torch.cat(
            [closest - s * a, closest + (1 - s) * a, other - t * b, other + (1 - t) * b]
        )

        torch.testing.assert_close(
            distance(points), lines(points), atol=1e-12, rtol=0.0
        )
        hessian = torch.autograd.functional.hessian(distance, points)
        torch.testing.assert_close(
            hessian,
            torch.autograd.functional.hessian(lines, points),
            atol=1e-9,
            rtol=0.0,
        )

    # Parallel, crossing and point segments: finite.
    start_a, end_a, start_b, end_b = _capsule_pairs()
    for k in range(9):
        points = torch.cat([start_a[k], end_a[k], start_b[k], end_b[k]])
        assert torch.isfinite(
            torch.autograd.functional.hessian(distance, points)
        ).all(), k


def test_capsule_capsule_keeps_float32_digits_for_near_parallel_segments():
    """Near-parallel crossing segments stay crossing in float32.

    `|a|²|b|² - (a.b)²` cancelled for near-parallel axes: segments crossing at 2e-4 rad
    were 6.6e-5 apart in float32. Oracle: `_segment_distance_brute` on the same float32
    end points in float64, which samples segment a every 5e-5 and projects each sample
    onto segment b (error under 1e-8 here, atol 1e-6).
    """
    angles = torch.tensor([2e-4, 1e-3, 1e-2], dtype=DT)
    tilt = so3.exp(torch.tensor([0.3, -0.7, 0.4], dtype=DT))
    direction = torch.stack(
        [angles.cos(), angles.sin(), torch.zeros_like(angles)], dim=-1
    )
    middle = torch.tensor([0.5, 0.0, 0.0], dtype=DT)
    origin = torch.tensor([0.3, -0.2, 0.7], dtype=DT)
    points = [torch.zeros(3, 3, dtype=DT), torch.eye(3, dtype=DT)[0].expand(3, 3)]
    # b crosses a at its middle.
    points += [middle - 0.5 * direction, middle + 0.5 * direction]

    single = [(so3.act(tilt, p) + origin).float() for p in points]
    zero = torch.zeros(3)
    distance = collision.capsule_capsule(
        *single[:2], radius_a=zero, start_b=single[2], end_b=single[3], radius_b=zero
    )
    expected = _segment_distance_brute(*(p.double() for p in single))
    # Still crossing, up to the rounding of the end points.
    assert expected.max() < 1e-6
    torch.testing.assert_close(distance.double(), expected, atol=1e-6, rtol=0.0)


def test_shapes_that_touch_are_zero_apart_to_float64_precision():
    """Touching shapes are zero apart to float64 precision.

    The norm's floor `sqrt(1e-24)` put touching shapes 1e-12 apart: a sphere at a box's
    centre read -0.999999999999 for its unit half-extents, and crossing segments 1e-12.
    """
    zero = torch.zeros(3, dtype=DT)
    eye = torch.eye(3, dtype=DT)
    radius = torch.tensor(0.0, dtype=DT)
    inside = collision.sphere_box(
        zero,
        radius,
        box_center=zero,
        box_rotation=eye,
        half_extents=torch.ones(3, dtype=DT),
    )
    assert inside.item() == -1.0

    crossing = collision.capsule_capsule(
        -eye[0], eye[0], radius_a=radius, start_b=-eye[1], end_b=eye[1], radius_b=radius
    )
    coincident = collision.sphere_sphere(zero, radius, center_b=zero, radius_b=radius)
    assert 0.0 <= crossing.item() < 1e-150 and 0.0 <= coincident.item() < 1e-150


# A subset of mjlab's G1 collision capsules, torso geoms moved into the URDF torso frame
# (-10 mm).
G1_CAPSULES = {
    "pelvis": [((0.0, 0.0, -0.08), (0.0, 0.0, -0.08), 0.07)],
    "left_hip_roll_link": [((0.02, 0.0, 0.0), (0.02, 0.0, -0.08), 0.06)],
    "right_hip_roll_link": [((0.02, 0.0, 0.0), (0.02, 0.0, -0.08), 0.06)],
    "left_hip_yaw_link": [((0.0, 0.0, -0.03), (-0.06, 0.0, -0.17), 0.055)],
    "torso_link": [
        ((0.01, 0.0, 0.07), (0.01, 0.0, 0.19), 0.09),
        ((0.0, 0.0, 0.42), (0.0, 0.0, 0.42), 0.06),
    ],
    "left_elbow_link": [((-0.01, 0.0, -0.01), (0.08, 0.0, -0.01), 0.035)],
    "left_wrist_pitch_link": [((-0.01, 0.0, 0.0), (0.06, 0.0, 0.0), 0.035)],
    "left_wrist_yaw_link": [((0.07, 0.0, 0.0), (0.15, -0.02, 0.0), 0.035)],
    "right_elbow_link": [((-0.01, 0.0, -0.01), (0.08, 0.0, -0.01), 0.035)],
    "right_wrist_pitch_link": [((-0.01, 0.0, 0.0), (0.06, 0.0, 0.0), 0.035)],
}


def test_g1_capsules_pose_pair_and_overlap_where_the_meshes_do():
    """G1 capsules pose by FK, pair like spheres and overlap like meshes."""
    g1 = br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=DT)
    capsules = collision.RobotCapsules.from_frames(g1, G1_CAPSULES)
    names = [g1.frame_names[frame] for frame in capsules.frame_ids.tolist()]
    q = torch.stack(
        [
            g1.random_configuration(generator=torch.Generator().manual_seed(seed))
            for seed in range(3)
        ]
    )
    state = forward_kinematics(g1, q)

    # Each segment is its frame's transform of the table's end points.
    starts, ends = capsules.segments(state)
    for c, frame in enumerate(capsules.frame_ids.tolist()):
        transform = state.frame_transforms[:, frame]
        assert torch.allclose(
            starts[:, c], transform[..., :3] @ capsules.starts[c] + transform[..., 3]
        )
        assert torch.allclose(
            ends[:, c], transform[..., :3] @ capsules.ends[c] + transform[..., 3]
        )

    # The same body (the two torso capsules) and one-joint neighbours never pair.
    pairs = collision.self_collision_pairs(g1, capsules)
    named = {(names[i], names[j]) for i, j in pairs.tolist()}
    assert ("torso_link", "torso_link") not in named and (
        "left_hip_roll_link",
        "left_hip_yaw_link",
    ) not in named
    assert ("left_elbow_link", "left_wrist_pitch_link") in named and (
        "pelvis",
        "left_hip_yaw_link",
    ) in named
    assert collision.self_capsule_distances(capsules, state, pairs=pairs).shape == (
        3,
        pairs.shape[0],
    )

    # At neutral, exactly the pairs whose meshes overlap overlap.
    neutral_state = forward_kinematics(g1, g1.q_neutral)
    neutral = collision.self_capsule_distances(capsules, neutral_state, pairs=pairs)
    overlapping = {
        (names[i], names[j])
        for (i, j), d in zip(pairs.tolist(), neutral.tolist())
        if d < 0
    }
    assert overlapping == {
        ("pelvis", "left_hip_roll_link"),
        ("pelvis", "right_hip_roll_link"),
        ("left_elbow_link", "left_wrist_pitch_link"),
        ("right_elbow_link", "right_wrist_pitch_link"),
    }


def _capsule_distances(model, capsules):
    """Return the (3, P) distances of `capsules` at three configurations.

    `model` is a copy of the float64 CPU G1. The three seeded configurations are drawn
    on the CPU in float64.
    """
    g1 = br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=DT)
    q = torch.stack(
        [
            g1.random_configuration(generator=torch.Generator().manual_seed(seed))
            for seed in range(3)
        ]
    )

    state = forward_kinematics(model, q.to(device=model.device, dtype=model.dtype))
    pairs = collision.self_collision_pairs(model, capsules).to(model.device)
    return collision.self_capsule_distances(capsules, state, pairs=pairs)


def test_capsules_to_holds_the_tables_from_frames_builds_in_that_dtype():
    """Capsules moved to float32 equal those `from_frames` builds in float32.

    Float64 capsules moved to float32 equal the capsules `from_frames` builds on the
    float32 model, bit for bit, and so do their distances. Those stay within float32's
    tolerance of the float64 ones, and the ids stay long.
    """
    g1 = br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=DT)
    g1_32 = g1.to(dtype=torch.float32)
    moved = collision.RobotCapsules.from_frames(g1, G1_CAPSULES).to(dtype=torch.float32)
    native = collision.RobotCapsules.from_frames(g1_32, G1_CAPSULES)

    assert moved.frame_ids.dtype == torch.long and torch.equal(
        moved.frame_ids, native.frame_ids
    )
    assert all(
        torch.equal(getattr(moved, name), getattr(native, name))
        for name in ("starts", "ends", "radii")
    )
    assert torch.equal(
        _capsule_distances(g1_32, moved), _capsule_distances(g1_32, native)
    )

    reference = _capsule_distances(
        g1, collision.RobotCapsules.from_frames(g1, G1_CAPSULES)
    )
    torch.testing.assert_close(_capsule_distances(g1_32, moved), reference.float())


@pytest.mark.cuda
def test_capsules_built_on_the_cpu_serve_a_cuda_model():
    """CPU capsules moved to CUDA serve the CUDA model as if built there.

    CPU capsules moved to CUDA equal the capsules `from_frames` builds on the CUDA
    model, come back to the CPU unchanged, and give the CUDA model's distances. Left on
    the CPU, they raise `DeviceMismatchError`.
    """
    g1 = br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=DT)
    g1_cuda = g1.to(device="cuda")
    capsules = collision.RobotCapsules.from_frames(g1, G1_CAPSULES)
    moved = capsules.to(device="cuda")
    native = collision.RobotCapsules.from_frames(g1_cuda, G1_CAPSULES)
    tables = ("frame_ids", "starts", "ends", "radii")

    assert all(getattr(moved, name).device.type == "cuda" for name in tables)
    assert all(
        torch.equal(getattr(moved, name), getattr(native, name)) for name in tables
    )
    assert all(
        torch.equal(getattr(moved.to(device="cpu"), name), getattr(capsules, name))
        for name in tables
    )

    distances = _capsule_distances(g1_cuda, moved)
    assert torch.equal(distances, _capsule_distances(g1_cuda, native))
    torch.testing.assert_close(distances.cpu(), _capsule_distances(g1, capsules))
    with pytest.raises(
        br.exceptions.DeviceMismatchError, match=r"pass capsules\.to\(device=cuda:0\)"
    ):
        capsules.segments(forward_kinematics(g1_cuda, g1_cuda.q_neutral))


@pytest.mark.cuda
def test_cuda_backward_is_bitwise_reproducible():
    """Two CUDA backward passes through posing and RNEA agree to the bit.

    Posing many points per frame and RNEA's per-column gathers repeat an index.
    Advanced indexing keeps their CUDA backward free of atomics (index_select's adds
    with them), so two backward passes agree to the bit.
    """

    g1 = br.load(
        g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=DT, device="cuda"
    )
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape):
        """Draw a seeded standard normal float64 CUDA tensor."""
        return torch.randn(*shape, dtype=DT, device="cuda", generator=generator)

    # 20 points per capsule frame: 220 points on 10 frames.
    table = collision.RobotCapsules.from_frames(g1, G1_CAPSULES)
    frame_ids = table.frame_ids.repeat_interleave(20)
    radii = torch.zeros(len(frame_ids), dtype=DT, device="cuda")
    spheres = collision.RobotSpheres(
        frame_ids=frame_ids, offsets=0.1 * randn(len(frame_ids), 3), radii=radii
    )
    capsules = collision.RobotCapsules(
        frame_ids=frame_ids,
        starts=0.1 * randn(len(frame_ids), 3),
        ends=0.1 * randn(len(frame_ids), 3),
        radii=radii,
    )

    q = g1.q_neutral.expand(64, -1).clone()
    q[:, 7:] += 0.3 * randn(64, g1.nq - 7)
    v = randn(64, g1.nv)
    a = randn(64, g1.nv)
    cases = {
        "centers": (
            lambda q: spheres.centers(forward_kinematics(g1, q)).square().sum(),
            (q,),
        ),
        "segments": (
            lambda q: sum(
                s.square().sum() for s in capsules.segments(forward_kinematics(g1, q))
            ),
            (q,),
        ),
        "inverse_dynamics": (
            lambda q, v, a: (
                br.inverse_dynamics(g1, forward_kinematics(g1, q), v=v, a=a)
                .square()
                .sum()
            ),
            (q, v, a),
        ),
    }

    def gradients(fn, inputs):
        """Return the gradient of `fn` with respect to copies of `inputs`."""
        leaves = [x.clone().requires_grad_(True) for x in inputs]
        return torch.autograd.grad(fn(*leaves), leaves)

    for name, (fn, inputs) in cases.items():
        first = gradients(fn, inputs)
        second = gradients(fn, inputs)
        assert all(torch.equal(x, y) for x, y in zip(first, second)), name
