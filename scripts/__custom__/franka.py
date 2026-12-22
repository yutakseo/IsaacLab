# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard teleoperation of a Franka Panda arm on a table with three cubes.

.. code-block:: bash

    # control the robot with the keyboard (click the viewport first so that it receives the key events)
    /isaac-sim/python.sh scripts/__custom__/franka.py

    # run an automatic pick-and-lift instead, to check that the environment works
    /isaac-sim/python.sh scripts/__custom__/franka.py --demo --headless

    # save one image of each camera and exit, to check what the cameras see
    /isaac-sim/python.sh scripts/__custom__/franka.py --check_cameras --headless

Three fixed RGB-D cameras (top, front, side) observe the table and a fourth one is mounted on the hand (wrist). Read them with :func:`camera_images`.

While teleoperating, the arrow keys orbit the viewport camera around the point it looks at and Page Up / Page Down zoom.
"""

import argparse
import sys
from pathlib import Path

# Allow Isaac Sim's python.sh to find Isaac Lab when its packages have not been installed.
_source_dir = Path(__file__).resolve().parents[2] / "source"
for _package in ("isaaclab", "isaaclab_assets"):
    _package_dir = _source_dir / _package
    if _package_dir.is_dir():
        sys.path.insert(0, str(_package_dir))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Keyboard teleoperation of a Franka Panda arm.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. All receive the same command.")
parser.add_argument("--lin_speed", type=float, default=0.25, help="End-effector linear speed (m/s).")
parser.add_argument("--ang_speed", type=float, default=1.0, help="End-effector angular speed (rad/s).")
parser.add_argument("--cam_speed", type=float, default=1.0, help="Speed of the camera orbit (rad/s) and zoom (1/s).")
parser.add_argument("--demo", action="store_true", help="Run an automatic pick-and-lift and exit.")
parser.add_argument("--check_cameras", action="store_true", help="Save one image of each camera and exit.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # the scene contains camera sensors

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import math
import time

import carb
import numpy as np
import omni.appwindow
import omni.usd
import torch
import usdrt
from PIL import Image

from pxr import Usd, UsdGeom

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
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_from_matrix,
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

CAMERAS = ("camera_top", "camera_front", "camera_side")
"""Names of the fixed cameras."""

WRIST_CAMERA = "camera_wrist"
"""Name of the camera on the hand."""

CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
"""Resolution of the cameras (pixels)."""

CAMERA_IMAGE_DIR = Path(__file__).resolve().parents[2] / "logs" / "franka_cameras"
"""Where the camera images are saved."""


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


def camera_cfg(
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    fov: float,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    near: float = 0.05,
) -> TiledCameraCfg:
    """Configuration of an RGB-D camera.

    Args:
        name: Path of the camera prim in the environment. The camera is fixed to its parent prim.
        eye: Position of the camera in the frame of its parent (m). For the environment, the robot base is the origin.
        target: Point at the center of the image (m).
        fov: Horizontal field of view (degrees).
        up: Direction that points up in the image. Must not be parallel to the viewing direction.
        near: Anything closer to the camera is not visible (m).
    """
    # axes of the camera frame in the ROS convention: x right, y down, z forward
    forward = torch.nn.functional.normalize(torch.tensor(target) - torch.tensor(eye), dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, torch.tensor(up)), dim=0)
    down = torch.linalg.cross(forward, right)
    quat = quat_from_matrix(torch.stack([right, down, forward], dim=1))
    aperture = 20.955
    return TiledCameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        offset=TiledCameraCfg.OffsetCfg(pos=eye, rot=tuple(quat.tolist()), convention="ros"),
        data_types=["rgb", "distance_to_image_plane"],
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=aperture / (2.0 * math.tan(math.radians(fov) / 2.0)),
            horizontal_aperture=aperture,
            clipping_range=(near, 10.0),
        ),
    )


def attach_wrist_camera(env: ManagerBasedEnv, env_ids: torch.Tensor | None):
    """Event that puts the wrist camera at its configured pose on the hand.

    When the simulation starts, the physics moves the arm while the camera stays behind. Without this event, the
    renderer (Fabric) keeps the camera at that wrong pose relative to the hand.
    """
    if WRIST_CAMERA not in env.scene.sensors:
        return
    stage = omni.usd.get_context().get_stage()
    fabric_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
    for prim in sim_utils.find_matching_prims(env.scene[WRIST_CAMERA].cfg.prim_path, stage):
        local = UsdGeom.Xformable(prim).GetLocalTransformation()
        fabric_prim = fabric_stage.GetPrimAtPath(str(prim.GetPath()))
        attribute = fabric_prim.GetAttribute("omni:fabric:localMatrix") if fabric_prim else None
        if attribute:  # does not exist if Fabric is turned off, then the pose is correct anyway
            attribute.Set(usdrt.Gf.Matrix4d(*[local[i][j] for i in range(4) for j in range(4)]))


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
    # straight down onto the table. In the image, up is away from the robot (+x) and left is +y.
    camera_top = camera_cfg("CameraTop", eye=(0.5, 0.0, 1.3), target=(0.5, 0.0, 0.0), fov=55.0, up=(1.0, 0.0, 0.0))
    # from the far side of the table, facing the robot
    camera_front = camera_cfg("CameraFront", eye=(1.5, 0.0, 0.5), target=(0.45, 0.0, 0.12), fov=55.0)
    # from the right side of the robot, across the table (there is a post on the left side of the table)
    camera_side = camera_cfg("CameraSide", eye=(0.5, -1.2, 0.45), target=(0.5, 0.0, 0.12), fov=55.0)
    # on the hand, looking at the point between the fingertips. The z-axis of the hand points to the fingertips.
    camera_wrist = camera_cfg(
        "Robot/panda_hand/CameraWrist",
        eye=(0.1, 0.0, 0.035),
        target=(0.0, 0.0, 0.14),
        fov=75.0,
        up=(1.0, 0.0, 0.0),
        near=0.01,
    )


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

    attach_wrist_camera = EventTerm(func=attach_wrist_camera, mode="startup")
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
        self.sim.render_interval = 2 * self.decimation  # cameras and viewport at 25 Hz, rendering is the slowest part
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


def camera_images(env: ManagerBasedEnv, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Latest images of a camera.

    The intrinsic matrices are in ``env.scene[name].data.intrinsic_matrices``, and the camera poses in the world frame
    in ``env.scene[name].data.pos_w`` and ``env.scene[name].data.quat_w_ros``.

    Returns:
        RGB image, uint8 of shape (num_envs, height, width, 3), and depth along the optical axis in meters, float of
        shape (num_envs, height, width). The depth is infinite where nothing is in range.
    """
    output = env.scene[name].data.output
    return output["rgb"][..., :3], output["distance_to_image_plane"][..., 0]


def save_camera_images(env: ManagerBasedEnv):
    """Save the RGB image (png) and the depth in meters (npy) of each camera of the first environment."""
    CAMERA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for name in (*CAMERAS, WRIST_CAMERA):
        rgb, depth = camera_images(env, name)
        Image.fromarray(rgb[0].cpu().numpy()).save(CAMERA_IMAGE_DIR / f"{stamp}_{name}.png")
        np.save(CAMERA_IMAGE_DIR / f"{stamp}_{name}_depth.npy", depth[0].cpu().numpy())
    print(f"[CAMERA] saved {stamp}_*.png and *_depth.npy to {CAMERA_IMAGE_DIR}", flush=True)


class CameraWindow:
    """Window that shows the images of the cameras of the first environment side by side."""

    NAMES = (*CAMERAS, WRIST_CAMERA)
    """Cameras to show."""

    UPDATE_INTERVAL = 5
    """Number of environment steps between updates. Copying the images from the GPU at every step is slow."""

    def __init__(self, env: ManagerBasedEnv):
        import omni.ui as ui

        self._env = env
        self._count = 0
        self._providers = {name: ui.ByteImageProvider() for name in self.NAMES}
        self._window = ui.Window("Cameras", width=1000, height=300)
        with self._window.frame:
            with ui.HStack(spacing=4):
                for name, provider in self._providers.items():
                    with ui.VStack():
                        ui.Label(name, height=20, alignment=ui.Alignment.CENTER)
                        ui.ImageWithProvider(provider)

    def update(self):
        """Show the latest images."""
        self._count += 1
        if self._count % self.UPDATE_INTERVAL != 0:
            return
        for name, provider in self._providers.items():
            rgb = camera_images(self._env, name)[0][0].cpu().numpy()
            rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
            provider.set_data_array(rgba, [CAMERA_WIDTH, CAMERA_HEIGHT])


class CameraOrbit:
    """Orbits the viewport camera around the point it looks at, for as long as the keys are held down.

    The view is read back from the viewport at every step, so this can be mixed freely with the mouse controls.
    """

    KEYS = {
        # key: (azimuth, elevation, zoom) direction
        "LEFT": (-1.0, 0.0, 0.0),
        "RIGHT": (1.0, 0.0, 0.0),
        "UP": (0.0, 1.0, 0.0),
        "DOWN": (0.0, -1.0, 0.0),
        "PAGE_UP": (0.0, 0.0, -1.0),
        "PAGE_DOWN": (0.0, 0.0, 1.0),
    }
    ELEVATION_LIMITS = (math.radians(-10.0), math.radians(85.0))
    DISTANCE_LIMITS = (0.2, 10.0)

    def __init__(self, env: ManagerBasedEnv, speed: float):
        self._sim = env.sim
        self._viewer = env.cfg.viewer
        self._step = speed * env.step_dt
        self._pressed = set()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)

    def close(self):
        """Stop listening to the keyboard."""
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)

    def _on_key(self, event, *args) -> bool:
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name in self.KEYS:
                self._pressed.add(event.input.name)
            elif event.input.name == "HOME":
                self._sim.set_camera_view(self._viewer.eye, self._viewer.lookat, self._viewer.cam_prim_path)
            elif event.input.name == "L":  # same key as for the robot: stop all motion
                self._pressed.clear()
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed.discard(event.input.name)
        return True

    def update(self):
        """Move the camera according to the pressed keys."""
        if not self._pressed:
            return
        azimuth_dir, elevation_dir, zoom_dir = (sum(self.KEYS[key][i] for key in self._pressed) for i in range(3))
        # current view
        camera = omni.usd.get_context().get_stage().GetPrimAtPath(self._viewer.cam_prim_path)
        camera_to_world = UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        eye = camera_to_world.ExtractTranslation()
        target = camera_to_world.Transform(camera.GetAttribute("omni:kit:centerOfInterest").Get())
        # move in spherical coordinates around the target
        x, y, z = eye - target
        distance = math.sqrt(x * x + y * y + z * z)
        azimuth = math.atan2(y, x) + azimuth_dir * self._step
        elevation = math.atan2(z, math.hypot(x, y)) + elevation_dir * self._step
        elevation = min(max(elevation, self.ELEVATION_LIMITS[0]), self.ELEVATION_LIMITS[1])
        distance *= math.exp(zoom_dir * self._step)
        distance = min(max(distance, self.DISTANCE_LIMITS[0]), self.DISTANCE_LIMITS[1])
        new_eye = (
            target[0] + distance * math.cos(elevation) * math.cos(azimuth),
            target[1] + distance * math.cos(elevation) * math.sin(azimuth),
            target[2] + distance * math.sin(elevation),
        )
        self._sim.set_camera_view(new_eye, tuple(target), self._viewer.cam_prim_path)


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
    save_requested = False

    def request_reset():
        nonlocal reset_requested
        reset_requested = True

    def request_save():
        nonlocal save_requested
        save_requested = True

    keyboard.add_callback("R", request_reset)
    keyboard.add_callback("P", request_save)
    camera = CameraOrbit(env, args_cli.cam_speed)
    camera_window = CameraWindow(env) if env.sim.has_gui() else None

    print(keyboard)
    print("\tOrbit the camera: arrow keys")
    print("\tZoom the camera in/out: Page Up/Page Down")
    print("\tReset the camera: Home")
    print("\tSave the images of the top, front and side cameras: P")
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
            camera.update()
            env.step(target.action(command[0, 6].item()))
            if camera_window is not None:
                camera_window.update()
            if save_requested:
                save_requested = False
                save_camera_images(env)
        # do not run faster than real time
        time.sleep(max(0.0, env.step_dt - (time.time() - start_time)))
    camera.close()


def check_cameras(env: ManagerBasedEnv):
    """Save one image of each camera, with the robot in its start pose."""
    target = EndEffectorTarget(env)
    with torch.inference_mode():
        for _ in range(25):  # let the scene settle and the renderer converge
            env.step(target.action(1.0))
        save_camera_images(env)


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
    if args_cli.check_cameras:
        check_cameras(env)
    elif args_cli.demo:
        run_demo(env)
    else:
        run_teleop(env)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
