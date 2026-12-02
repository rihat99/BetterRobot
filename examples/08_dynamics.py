"""Gravity compensation by inverse dynamics, verified with forward dynamics."""

import torch

import better_robot as br
from better_robot.model import JointRevolute


def build_pendulum() -> br.Model:
    """Build a one-joint pendulum with a gravity-sensitive center of mass."""
    builder = br.ModelBuilder("pendulum")
    builder.add_body("base", mass=0.0)

    # The center of mass sits off the joint axis, so gravity loads the joint.
    com = torch.tensor([0.3, 0.0, 0.0])
    inertia = torch.diag(torch.tensor([0.2, 0.3, 0.4]))
    builder.add_body("link", mass=2.0, com=com, inertia=inertia)

    builder.add_joint(
        "shoulder",
        kind=JointRevolute(axis=(0.0, 1.0, 0.0)),
        parent="base",
        child="link",
        origin=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        lower=-2.0,
        upper=2.0,
    )

    return br.io.build_model(builder.finalize(), dtype=torch.float64)


def run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute gravity torque and recover the requested zero acceleration."""
    model = build_pendulum()
    q = torch.tensor([0.4], dtype=torch.float64)
    velocity = torch.zeros(model.nv, dtype=torch.float64)
    desired_acceleration = torch.zeros_like(velocity)

    state = br.forward_kinematics(model, q)
    gravity_torque = br.inverse_dynamics(
        model, state, v=velocity, a=desired_acceleration
    )
    recovered_acceleration = br.forward_dynamics(
        model, state, v=velocity, tau=gravity_torque
    )
    round_trip_error = (recovered_acceleration - desired_acceleration).abs().max()

    print(f"gravity-compensation torque: {gravity_torque.tolist()}")
    print(f"forward-dynamics round-trip max error: {round_trip_error.item():.3e}")
    return gravity_torque, recovered_acceleration, round_trip_error


if __name__ == "__main__":
    run()
