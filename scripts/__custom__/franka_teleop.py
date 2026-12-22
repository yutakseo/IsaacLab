# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard teleoperation of a Franka Panda arm on a table with three cubes.

.. code-block:: bash

    # control the robot with the keyboard (click the viewport first so that it receives the key events)
    ./isaaclab.sh -p scripts/__custom__/franka_teleop.py

    # run an automatic pick-and-lift instead, to check that the environment works
    ./isaaclab.sh -p scripts/__custom__/franka_teleop.py --demo --headless

"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Keyboard teleoperation of a Franka Panda arm.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. All receive the same command.")
parser.add_argument("--lin_speed", type=float, default=0.25, help="End-effector linear speed (m/s).")
parser.add_argument("--ang_speed", type=float, default=1.0, help="End-effector angular speed (rad/s).")
parser.add_argument("--demo", action="store_true", help="Run an automatic pick-and-lift and exit.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_mul,
    subtract_frame_transforms,
)

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

CUBE_SIZE = 0.045
"""Edge length of the cubes (m). The gripper opens up to 0.08 m."""

TCP_OFFSET = (0.0, 0.0, 0.1034)
"""Position of the point between the fingertips, in the ``panda_hand`` frame (m)."""

WORKSPACE_MIN = (0.25, -0.5, 0.01)
WORKSPACE_MAX = (0.75, 0.5, 0.7)
"""Limits of the commanded end-effector position in the robot base frame (m). The table top is at z = 0."""

MAX_POS_LEAD = 0.05
MAX_ROT_LEAD = 0.4
"""How far the target may run ahead of the robot (m, rad), e.g. when the arm is blocked or at a joint limit."""


##
# Environment
##


def cube_cfg(name: str, y: float, color: tuple[float, float, float]) -> RigidObjectCfg:
    """Configuration of a colored cube lying on the table."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, y, CUBE_SIZE / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=5.0
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
    )


def reset_cube_cfg(name: str) -> EventTerm:
    """Event that randomizes the pose of a cube on reset, without letting the cubes overlap."""
    return EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.08, 0.08), "y": (-0.04, 0.04), "yaw": (-0.3, 0.3)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(name),
        },
    )


@configclass
class FrankaSceneCfg(InteractiveSceneCfg):
    """A Franka arm mounted on a table with three cubes."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0), rot=(0.707, 0.0, 0.0, 0.707)),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )
    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        # start with the gripper pointing straight down
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.2,
                "panda_joint3": 0.0,
                "panda_joint4": -2.5,
                "panda_joint5": 0.0,
                "panda_joint6": 2.3,
                "panda_joint7": 0.785,
                "panda_finger_joint.*": 0.04,
            }
        ),
    )
    cube_red = cube_cfg("CubeRed", -0.2, (0.8, 0.1, 0.1))
    cube_green = cube_cfg("CubeGreen", 0.0, (0.1, 0.7, 0.1))
    cube_blue = cube_cfg("CubeBlue", 0.2, (0.1, 0.2, 0.8))


@configclass
class ActionsCfg:
    """End-effector pose in the robot base frame (x, y, z, qw, qx, qy, qz), then gripper (>= 0 open, < 0 close)."""

    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class ObservationsCfg:
    """Joint state and cube positions."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        cube_red_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_red")})
        cube_green_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_green")})
        cube_blue_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube_blue")})

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset the robot to its default pose and scatter the cubes."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_cube_red = reset_cube_cfg("cube_red")
    reset_cube_green = reset_cube_cfg("cube_green")
    reset_cube_blue = reset_cube_cfg("cube_blue")


@configclass
class FrankaTeleopEnvCfg(ManagerBasedEnvCfg):
    """Configuration of the teleoperation environment."""

    scene: FrankaSceneCfg = FrankaSceneCfg(num_envs=1, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2
        self.sim.dt = 0.01  # physics at 100 Hz, control at 50 Hz
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.00625
        self.viewer.eye = (1.6, 1.2, 0.9)
        self.viewer.lookat = (0.4, 0.0, 0.1)


##
# Control
##


class EndEffectorTarget:
    """Integrates velocity-like commands into an end-effector pose target.

    Keeping an absolute target makes the arm hold its pose when no key is pressed, even with a cube in the gripper.
    """

    def __init__(self, env: ManagerBasedEnv):
        self._robot: Articulation = env.scene["robot"]
        self._hand_id = self._robot.find_bodies("panda_hand")[0][0]
        self._offset = torch.tensor(TCP_OFFSET, device=env.device).repeat(env.num_envs, 1)
        self._pos_min = torch.tensor(WORKSPACE_MIN, device=env.device)
        self._pos_max = torch.tensor(WORKSPACE_MAX, device=env.device)
        self.reset()

    def reset(self):
        """Set the target to the current end-effector pose."""
        self.pos, self.quat = self.current_pose()

    def current_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current end-effector pose in the robot base frame."""
        data = self._robot.data
        hand_pos, hand_quat = subtract_frame_transforms(
            data.root_pos_w, data.root_quat_w, data.body_pos_w[:, self._hand_id], data.body_quat_w[:, self._hand_id]
        )
        return combine_frame_transforms(hand_pos, hand_quat, self._offset)

    def move(self, delta_pos: torch.Tensor, delta_rot: torch.Tensor):
        """Move the target by a translation and a rotation vector, both of shape (num_envs, 3) in the base frame."""
        pos, quat = self.current_pose()
        # translation: stay inside the workspace and close to the robot
        moved = delta_pos != 0
        new_pos = (self.pos + delta_pos).clamp(self._pos_min, self._pos_max)
        new_pos = pos + (new_pos - pos).clamp(-MAX_POS_LEAD, MAX_POS_LEAD)
        self.pos = torch.where(moved, new_pos, self.pos)
        # rotation: ignore the command if it would only increase an already large error
        angle = delta_rot.norm(dim=-1)
        axis = delta_rot / angle.clamp(min=1e-9).unsqueeze(-1)
        new_quat = quat_mul(quat_from_angle_axis(angle, axis), self.quat)
        new_error = quat_error_magnitude(new_quat, quat)
        accept = (angle > 0) & ((new_error < MAX_ROT_LEAD) | (new_error < quat_error_magnitude(self.quat, quat)))
        self.quat = torch.where(accept.unsqueeze(-1), new_quat, self.quat)

    def action(self, gripper: float) -> torch.Tensor:
        """Action that tracks the target. A negative gripper value closes the gripper."""
        return torch.cat([self.pos, self.quat, torch.full_like(self.pos[:, :1], gripper)], dim=-1)


def run_teleop(env: ManagerBasedEnv):
    """Control the robot with the keyboard until the application is closed."""
    keyboard = Se3Keyboard(
        Se3KeyboardCfg(
            pos_sensitivity=args_cli.lin_speed * env.step_dt,
            rot_sensitivity=args_cli.ang_speed * env.step_dt,
            sim_device=env.device,
        )
    )
    reset_requested = False

    def request_reset():
        nonlocal reset_requested
        reset_requested = True

    keyboard.add_callback("R", request_reset)

    print(keyboard)
    print("\tReset the scene: R")
    print("\tStop all motion and open the gripper (use it if a key gets stuck): L", flush=True)

    target = EndEffectorTarget(env)
    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            if reset_requested:
                reset_requested = False
                env.reset()
                keyboard.reset()
                target.reset()
            command = keyboard.advance().repeat(env.num_envs, 1)
            target.move(command[:, :3], command[:, 3:6])
            env.step(target.action(command[0, 6].item()))
        # do not run faster than real time
        time.sleep(max(0.0, env.step_dt - (time.time() - start_time)))


def run_demo(env: ManagerBasedEnv) -> bool:
    """Pick up the green cube and lift it. Returns whether the cube was lifted in all environments."""
    target = EndEffectorTarget(env)
    cube = env.scene["cube_green"]
    robot = env.scene["robot"]
    max_step = args_cli.lin_speed * env.step_dt
    no_rotation = torch.zeros(env.num_envs, 3, device=env.device)

    with torch.inference_mode():
        cube_pos, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cube.data.root_pos_w)
        up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
        # (goal position, gripper command, duration in seconds)
        phases = [
            (cube_pos + 0.15 * up, 1.0, 3.0),  # above the cube
            (cube_pos, 1.0, 2.0),  # down
            (cube_pos, -1.0, 1.0),  # grasp
            (cube_pos + 0.25 * up, -1.0, 3.0),  # lift
        ]
        for goal, gripper, duration in phases:
            for _ in range(int(duration / env.step_dt)):
                target.move((goal - target.pos).clamp(-max_step, max_step), no_rotation)
                env.step(target.action(gripper))

        height = cube.data.root_pos_w[:, 2]
        tracking_error = (target.current_pose()[0] - target.pos).norm(dim=-1)
    success = bool((height > 0.2).all())
    print(f"[DEMO] cube height (m): {[round(h, 3) for h in height.tolist()]}")
    print(f"[DEMO] end-effector tracking error (m): {[round(e, 4) for e in tracking_error.tolist()]}")
    print(f"[DEMO] {'SUCCESS' if success else 'FAILED'}", flush=True)
    return success


def main():
    """Create the environment and run it."""
    env_cfg = FrankaTeleopEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env = ManagerBasedEnv(cfg=env_cfg)
    env.reset()
    if args_cli.demo:
        run_demo(env)
    else:
        run_teleop(env)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
