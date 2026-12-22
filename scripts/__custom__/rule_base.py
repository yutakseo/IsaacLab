# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rule-based pick-and-place: YOLO finds the cubes in the camera images, fixed rules move the arm.

The scene, the cameras and the arm control come from ``franka.py``.

.. code-block:: bash

    # scatter the cubes, pick them up in random order, stack them to a tower, and repeat until the window is closed
    ./isaaclab.sh -p scripts/__custom__/rule_base.py

    # put them down in a row instead
    ./isaaclab.sh -p scripts/__custom__/rule_base.py --task row

    # only one cube / measure the success rate
    ./isaaclab.sh -p scripts/__custom__/rule_base.py --target green
    ./isaaclab.sh -p scripts/__custom__/rule_base.py --trials 10 --headless

    # train the detector again, e.g. after changing the objects or the cameras
    ./isaaclab.sh -p scripts/__custom__/rule_base.py --collect 1200 --headless
    ./isaaclab.sh -p scripts/__custom__/rule_base.py --train

The detector needs ultralytics. Install it without its dependencies, which would replace the numpy version that
Isaac Sim needs: ``/isaac-sim/python.sh -m pip install --no-deps ultralytics ultralytics-thop``

How a cube is picked:

1. Observe: move the arm out of the view and detect the cubes in the three images.
2. Locate: turn the depth inside the boxes into 3D points. The top face gives the center and the yaw of the cube.
3. Grasp: go above the cube, turn the gripper parallel to its sides, go down, close.
4. Check: the fingers must be held apart by the cube after lifting. Otherwise start again from 1.
5. Place: put the cube on top of the tower, whose height is measured with the top camera, or at its goal in the row.

The true cube poses of the simulator are only used for the labels of the training images and to print the errors.
"""

import argparse
import ctypes
import os
import shutil
import sys
from pathlib import Path

# ultralytics must neither install packages into Isaac Sim's python nor send usage statistics
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"



def _preload_cudnn():
    """Load the cuDNN for CUDA 12 that comes with Isaac Sim, before torch loads another one.

    If a package has also installed cuDNN for CUDA 13 (nvidia-cudnn-cu13), torch picks that one. With a driver for
    CUDA 12 every convolution then fails with CUDNN_STATUS_NOT_INITIALIZED.
    """
    for path in map(Path, sys.path):
        library = path / "nvidia" / "cudnn" / "lib" / "libcudnn.so.9"
        if library.is_file() and any(path.glob("nvidia_cudnn_cu12-*.dist-info")):
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            return


_preload_cudnn()

COLORS = ("red", "green", "blue")
"""Colors of the cubes. The index is the class of the detector."""

WEIGHTS = Path(__file__).resolve().parent / "cube_yolo.pt"
"""Trained detector."""

LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "franka_rule_base"
"""Training images, training logs and images of the detections."""

parser = argparse.ArgumentParser(
    description="Rule-based pick-and-place with YOLO. Also accepts the arguments of franka.py, e.g. --headless.",
)
parser.add_argument("--task", choices=("tower", "row"), default="tower", help="What to do with the cubes.")
parser.add_argument("--target", choices=(*COLORS, "all"), default="all", help="Cube to pick.")
parser.add_argument("--trials", type=int, default=0, help="Number of rounds. 0 repeats until closed.")
parser.add_argument("--seed", type=int, default=None, help="Seed of the random cube poses. Default: different every time.")
parser.add_argument("--collect", type=int, default=0, metavar="N", help="Replace the training images by about N new ones and exit.")
parser.add_argument("--train", action="store_true", help="Train the detector on the collected images and exit.")
parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")


def train(epochs: int):
    """Fine-tune a small pretrained YOLO on the collected images. Does not need the simulator."""
    import torch
    from ultralytics import YOLO

    dataset = LOG_DIR / "dataset" / "data.yaml"
    if not dataset.is_file():
        raise SystemExit(f"No training images in {dataset.parent}. Run with --collect 1200 --headless first.")
    pretrained = LOG_DIR / "yolo11n.pt"
    if not pretrained.is_file():
        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
        torch.hub.download_url_to_file(url, str(pretrained))
    model = YOLO(pretrained)
    model.train(
        data=str(dataset),
        epochs=epochs,
        imgsz=640,
        batch=32,
        workers=0,  # worker processes need more shared memory than docker provides by default (64 MB)
        cache="ram",
        project=str(LOG_DIR),
        name="train",
        exist_ok=True,
        hsv_h=0.0,  # the color is the class, so it must not be changed
        close_mosaic=5,
        amp=False,
        plots=False,
    )
    shutil.copy(LOG_DIR / "train" / "weights" / "best.pt", WEIGHTS)
    print(f"[TRAIN] saved the detector to {WEIGHTS}", flush=True)


args_rule, _other_args = parser.parse_known_args()
if args_rule.train:
    train(args_rule.epochs)
    sys.exit(0)
if not args_rule.collect and not WEIGHTS.is_file():
    raise SystemExit(f"The detector {WEIGHTS} does not exist. Run with --collect 1200 --headless, then with --train.")

# importing franka parses the remaining arguments and launches the simulator
sys.argv = [sys.argv[0], *_other_args]
import franka  # noqa: E402

"""Rest everything follows."""

import math

import cv2
import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils.math import (
    axis_angle_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    quat_unique,
)

OPEN, CLOSE = 1.0, -1.0
"""Gripper commands."""

OBSERVE_POS = (0.3, 0.0, 0.5)
"""End-effector position from which the arm does not hide the cubes from the cameras (m)."""

PLACE_POS = {"red": (0.7, -0.2), "green": (0.7, 0.0), "blue": (0.7, 0.2)}
"""Where to put down the cubes for the row (m)."""

TOWER_POS = (0.7, 0.0)
"""Where to build the tower (m)."""

TOWER_DISTANCE = 0.16
"""Smallest distance of scattered cubes to the tower (m). The hand must not hit the tower when it grasps a cube."""

SCATTER_MIN, SCATTER_MAX = (0.36, -0.35), (0.6, 0.35)
"""Area in which the cubes are scattered (m). It ends before the goals, so that no cube blocks them."""

SCATTER_DISTANCE = 0.12
"""Smallest distance between the centers of scattered cubes (m). The open gripper needs space next to a cube."""

HOVER_HEIGHT = 0.15
"""Height above the cube before going down and after lifting (m)."""

FAST, SLOW = 0.4, 0.12
"""Speeds for moving freely and near the cubes (m/s)."""

TURN_SPEED = 1.5
"""Angular speed (rad/s)."""

MIN_CONFIDENCE = 0.5
"""Detections with a lower confidence are ignored."""

NEVER = 10**9
"""Render interval that turns off rendering."""

MAX_ATTEMPTS = 3
"""Number of times to try to pick a cube."""


##
# Perception
##


class CubeDetector:
    """Finds the cubes in the camera images with YOLO and computes their poses from the depth."""

    def __init__(self, env: ManagerBasedEnv):
        from ultralytics import YOLO

        self._env = env
        self._model = YOLO(WEIGHTS)

    def detect(self) -> dict[str, dict[str, tuple[list[int], float]]]:
        """Box (x1, y1, x2, y2) in pixels and confidence of the best detection per camera and color."""
        # YOLO expects BGR images
        images = [franka.camera_images(self._env, name)[0][0].cpu().numpy()[..., ::-1] for name in franka.CAMERAS]
        images = [np.ascontiguousarray(image) for image in images]
        results = self._model.predict(images, conf=MIN_CONFIDENCE, device=self._env.device, verbose=False)
        detections = {}
        for name, result in zip(franka.CAMERAS, results):
            detections[name] = {}
            for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                color = COLORS[int(cls)]
                if color not in detections[name] or conf > detections[name][color][1]:
                    detections[name][color] = ([round(value) for value in box], conf)
        return detections

    def locate(self, detections: dict, color: str) -> tuple[torch.Tensor, float] | None:
        """Center of a cube on the table in the robot base frame (m) and its yaw in [-45, 45) degrees (rad).

        Returns None if no camera sees the cube.
        """
        clouds = [self._points(name, found[color][0]) for name, found in detections.items() if color in found]
        clouds = [cloud for cloud in clouds if len(cloud) >= 20]
        if not clouds:
            return None
        # drop cameras that disagree with the others, e.g. because of a wrong detection
        centers = torch.stack([cloud[:, :2].median(dim=0).values for cloud in clouds])
        center = centers.median(dim=0).values
        clouds = [c for c, xy in zip(clouds, centers) if (xy - center).norm() < franka.CUBE_SIZE]
        if not clouds:
            return None
        points = torch.cat(clouds)
        # the points of the top face form a square, seen from above
        top_z = points[:, 2].quantile(0.95)
        top = points[(points[:, 2] - top_z).abs() < 0.004]
        top = top[(top[:, :2] - top[:, :2].median(dim=0).values).norm(dim=1) < 0.8 * franka.CUBE_SIZE]
        if len(top) < 10:
            return None
        rect = cv2.minAreaRect(top[:, :2].cpu().numpy().astype(np.float32) * 1000.0)  # in mm
        corners = cv2.boxPoints(rect)
        edge = corners[1] - corners[0]
        yaw = (math.atan2(edge[1], edge[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4  # same after a quarter turn
        position = [rect[0][0] / 1000.0, rect[0][1] / 1000.0, top_z.item() - franka.CUBE_SIZE / 2]
        return torch.tensor([position], device=self._env.device), yaw

    def tower_top(self) -> float | None:
        """Height of the top of the tower in the robot base frame (m), or None if there is no tower."""
        image = [0, 0, franka.CAMERA_WIDTH, franka.CAMERA_HEIGHT]
        points = self._points("camera_top", image, max_height=5 * franka.CUBE_SIZE)
        center = torch.tensor(TOWER_POS, device=points.device)
        points = points[(points[:, :2] - center).norm(dim=1) < franka.CUBE_SIZE / 4]
        return points[:, 2].median().item() if len(points) >= 10 else None

    def _points(self, camera_name: str, box: list[int], max_height: float = 2 * franka.CUBE_SIZE) -> torch.Tensor:
        """3D points in the robot base frame of what is on the table inside a box."""
        depth = franka.camera_images(self._env, camera_name)[1][0]
        data = self._env.scene[camera_name].data
        x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), box[2], box[3]
        depth = depth[y1:y2, x1:x2]
        v, u = torch.meshgrid(
            torch.arange(depth.shape[0], device=depth.device) + y1 + 0.5,
            torch.arange(depth.shape[1], device=depth.device) + x1 + 0.5,
            indexing="ij",
        )
        valid = depth.isfinite()
        u, v, depth = u[valid], v[valid], depth[valid]
        k = data.intrinsic_matrices[0]
        points = torch.stack([(u - k[0, 2]) / k[0, 0] * depth, (v - k[1, 2]) / k[1, 1] * depth, depth], dim=1)
        # camera -> world -> robot base
        robot = self._env.scene["robot"].data
        points = quat_apply(data.quat_w_ros[:1].expand(len(points), 4), points) + data.pos_w[:1]
        points = quat_apply_inverse(robot.root_quat_w[:1].expand(len(points), 4), points - robot.root_pos_w[:1])
        # neither the table nor something above the cubes
        return points[(points[:, 2] > 0.01) & (points[:, 2] < max_height)]


def draw_detections(image: np.ndarray, found: dict[str, tuple[list[int], float]]) -> np.ndarray:
    """Copy of an RGB image with the boxes drawn on it."""
    image = np.ascontiguousarray(image).copy()
    for color, (box, conf) in found.items():
        rgb = tuple(255 if name == color else 0 for name in COLORS)
        cv2.rectangle(image, box[:2], box[2:], rgb, 2)
        cv2.putText(image, f"{color} {conf:.2f}", (box[0], box[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rgb, 2)
    return image


def save_detections(env: ManagerBasedEnv, detections: dict):
    """Save the images of the three cameras with the detections, side by side."""
    images = [
        draw_detections(franka.camera_images(env, name)[0][0].cpu().numpy(), detections[name])
        for name in franka.CAMERAS
    ]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack(images)).save(LOG_DIR / "detections.png")


class DetectionWindow(franka.CameraWindow):
    """Camera window that also shows the live detections."""

    NAMES = franka.CAMERAS

    def __init__(self, env: ManagerBasedEnv, detector: CubeDetector):
        super().__init__(env)
        self._detector = detector

    def update(self):
        """Detect the cubes in the latest images and show them."""
        self._count += 1
        if self._count % self.UPDATE_INTERVAL != 0:
            return
        detections = self._detector.detect()
        for name, provider in self._providers.items():
            rgb = draw_detections(franka.camera_images(self._env, name)[0][0].cpu().numpy(), detections[name])
            rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
            provider.set_data_array(rgba, [franka.CAMERA_WIDTH, franka.CAMERA_HEIGHT])


##
# Rules
##


class AppClosed(Exception):
    """The user closed the simulator."""


class PickAndPlace:
    """Picks up cubes and puts them down with a fixed sequence of motions."""

    def __init__(self, env: ManagerBasedEnv):
        self._env = env
        self._detector = CubeDetector(env)
        self._window = DetectionWindow(env, self._detector) if env.sim.has_gui() else None
        self._robot = env.scene["robot"]
        self._finger_ids = self._robot.find_joints("panda_finger.*")[0]
        self._target = franka.EndEffectorTarget(env)
        self._down = self._target.quat.clone()  # the robot starts with the gripper pointing down
        self._gripper = OPEN
        if self._window is None:
            env.cfg.sim.render_interval = NEVER  # nobody is watching: only render to detect the cubes

    def scatter(self):
        """Move the arm out of the way and scatter the cubes over the table."""
        self._go_to_observe()
        _randomize_cubes(self._env, SCATTER_MIN, SCATTER_MAX, SCATTER_DISTANCE, keep_out=(TOWER_POS, TOWER_DISTANCE))

    def run(self, color: str) -> bool:
        """Pick up a cube and put it down at its goal. Returns whether the rules consider it done."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            pose = self._observe(color)
            if pose is None:
                print(f"[{color}] attempt {attempt}: not detected", flush=True)
                continue
            tower_top = self._detector.tower_top() if args_rule.task == "tower" else None
            if self._pick(*pose):
                # on the table, a cube has the same height as where it was picked
                height = pose[0][0, 2].item() if tower_top is None else tower_top + franka.CUBE_SIZE / 2
                self._place(TOWER_POS if args_rule.task == "tower" else PLACE_POS[color], height)
                return True
            print(f"[{color}] attempt {attempt}: grasp failed", flush=True)
        return False

    def check_tower(self) -> int:
        """Look at the finished tower. Returns how many cubes high it is."""
        self._observe_scene()
        top = self._detector.tower_top()
        return 0 if top is None else round(top / franka.CUBE_SIZE)

    def step(self):
        """Hold the current target for one step."""
        if not franka.simulation_app.is_running():
            raise AppClosed
        self._env.step(self._target.action(self._gripper))
        if self._window is not None:
            self._window.update()

    def _go_to_observe(self):
        self._set_gripper(OPEN)
        # go up first so that the gripper does not hit a cube
        up = self._target.pos.clone()
        up[:, 2] = up[:, 2].clamp(min=0.25)
        self._move_to(up, 0.0, FAST)
        self._move_to(torch.tensor([OBSERVE_POS], device=self._env.device), 0.0, FAST)

    def _observe_scene(self) -> dict:
        self._go_to_observe()
        # let the images catch up with the motion, the renderer blends them with the previous frames
        render_interval = self._env.cfg.sim.render_interval
        self._env.cfg.sim.render_interval = min(render_interval, self._env.cfg.decimation)
        self._wait(1.0)
        self._env.cfg.sim.render_interval = render_interval
        detections = self._detector.detect()
        save_detections(self._env, detections)
        return detections

    def _observe(self, color: str) -> tuple[torch.Tensor, float] | None:
        detections = self._observe_scene()
        pose = self._detector.locate(detections, color)
        if pose is not None:
            seen_by = [name.removeprefix("camera_") for name in franka.CAMERAS if color in detections[name]]
            error = (pose[0] - self._true_position(color)).norm().item() * 1000
            position = [round(value, 3) for value in pose[0][0].tolist()]
            print(
                f"[{color}] at {position} m, yaw {math.degrees(pose[1]):.0f} deg, seen by {seen_by}"
                f" (true error {error:.1f} mm)",
                flush=True,
            )
        return pose

    def _pick(self, position: torch.Tensor, yaw: float) -> bool:
        above = position.clone()
        above[:, 2] += HOVER_HEIGHT
        reached = self._move_to(above, yaw, FAST) and self._move_to(position, yaw, SLOW)
        if not reached:
            return False
        self._set_gripper(CLOSE)
        self._move_to(above, yaw, FAST)
        return self._is_holding()

    def _place(self, xy: tuple[float, float], height: float):
        """Put the held cube down so that its center is at the given position (m)."""
        goal = torch.tensor([[*xy, height + 0.001]], device=self._env.device)
        self._goal = goal
        above = goal.clone()
        above[:, 2] += HOVER_HEIGHT
        self._move_to(above, 0.0, FAST)
        self._move_to(goal, 0.0, SLOW)
        self._set_gripper(OPEN)
        self._move_to(above, 0.0, FAST)

    def _is_holding(self) -> bool:
        """Whether an object as wide as a cube keeps the closed fingers apart."""
        width = self._robot.data.joint_pos[0, self._finger_ids].sum().item()
        return abs(width - franka.CUBE_SIZE) < 0.01

    def _set_gripper(self, command: float):
        if command != self._gripper:
            self._gripper = command
            self._wait(0.6)

    def _wait(self, duration: float):
        for _ in range(round(duration / self._env.step_dt)):
            self.step()

    def _move_to(self, position: torch.Tensor, yaw: float, speed: float) -> bool:
        """Move in a straight line with the gripper pointing down. Returns whether the goal was reached."""
        dt = self._env.step_dt
        axis = torch.tensor([[0.0, 0.0, 1.0]], device=self._env.device)
        goal_quat = quat_mul(quat_from_angle_axis(torch.tensor([yaw], device=self._env.device), axis), self._down)
        duration = (position - self._target.pos).norm().item() / speed + math.pi / 4 / TURN_SPEED
        for _ in range(round((duration + 2.0) / dt)):
            delta_pos = position - self._target.pos
            delta_pos *= min(1.0, speed * dt / max(delta_pos.norm().item(), 1e-9))
            delta_rot = axis_angle_from_quat(quat_unique(quat_mul(goal_quat, quat_conjugate(self._target.quat))))
            delta_rot *= min(1.0, TURN_SPEED * dt / max(delta_rot.norm().item(), 1e-9))
            self._target.move(delta_pos, delta_rot)
            self.step()
            pos, quat = self._target.current_pose()
            rot_error = axis_angle_from_quat(quat_unique(quat_mul(goal_quat, quat_conjugate(quat)))).norm().item()
            if (position - pos).norm().item() < 0.004 and rot_error < 0.03:
                return True
        return False

    def _true_position(self, color: str) -> torch.Tensor:
        """True position of a cube in the robot base frame. Only for printing errors."""
        robot = self._robot.data
        return quat_apply_inverse(
            robot.root_quat_w[:1], self._env.scene[f"cube_{color}"].data.root_pos_w[:1] - robot.root_pos_w[:1]
        )

    def is_placed(self, color: str) -> bool:
        """Whether a cube really lies where it was put down last. Only for printing the success rate."""
        offset = (self._true_position(color) - self._goal)[0]
        return offset[:2].norm().item() < 0.01 and abs(offset[2].item()) < 0.008


def run_task(env: ManagerBasedEnv):
    """Scatter the cubes and tidy them up again, for the given number of rounds or until the simulator is closed."""
    successes = picks = rounds = 0
    try:
        with torch.inference_mode():
            task = PickAndPlace(env)
            while args_rule.trials == 0 or rounds < args_rule.trials:
                rounds += 1
                task.scatter()
                if args_rule.target == "all":
                    colors = [COLORS[i] for i in torch.randperm(len(COLORS)).tolist()]
                else:
                    colors = [args_rule.target]
                print(f"[ROUND {rounds}] order: {', '.join(colors)}", flush=True)
                for color in colors:
                    done = task.run(color)
                    placed = done and task.is_placed(color)
                    successes += placed
                    picks += 1
                    print(f"[{color}] {'SUCCESS' if placed else 'FAILED'}", flush=True)
                if args_rule.task == "tower":
                    print(f"[TOWER] {task.check_tower()} of {len(colors)} cubes high", flush=True)
                print(f"[RESULT] {successes}/{picks} cubes placed in {rounds} rounds", flush=True)
            while env.sim.has_gui():  # keep the window open
                task.step()
    except AppClosed:
        pass


##
# Training images
##


def collect(env: ManagerBasedEnv, num_images: int):
    """Save images of random scenes, labeled with the segmentation of the simulator."""
    dataset = LOG_DIR / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)
    for split in ("train", "val"):
        (dataset / "images" / split).mkdir(parents=True)
        (dataset / "labels" / split).mkdir(parents=True)
    names = "\n".join(f"  {i}: cube_{color}" for i, color in enumerate(COLORS))
    (dataset / "data.yaml").write_text(f"path: {dataset}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")

    robot = env.scene["robot"]
    light = sim_utils.get_current_stage().GetPrimAtPath("/World/Light").GetAttribute("inputs:intensity")
    num_scenes = math.ceil(num_images / (env.num_envs * len(franka.CAMERAS)))
    count = 0
    with torch.inference_mode():
        for scene in range(num_scenes):
            split = "val" if scene >= 0.85 * num_scenes else "train"
            _randomize_cubes(env, (0.35, -0.4), (0.75, 0.4), 1.5 * franka.CUBE_SIZE, floating_ratio=0.2)
            joint_pos = robot.data.default_joint_pos.clone()
            joint_pos[:, :7] += 0.8 * (torch.rand_like(joint_pos[:, :7]) - 0.5)
            robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
            robot.set_joint_position_target(joint_pos)
            light.Set(float(np.random.uniform(1000.0, 4000.0)))
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            for _ in range(16):  # the renderer accumulates frames, otherwise the previous scene shines through
                env.sim.render()
            for name in franka.CAMERAS:
                camera = env.scene[name]
                camera.update(0.0, force_recompute=True)
                rgb = franka.camera_images(env, name)[0].cpu().numpy()
                segmentation = camera.data.output["semantic_segmentation"][..., 0].cpu().numpy()
                id_to_labels = camera.data.info["semantic_segmentation"]["idToLabels"]
                for i in range(env.num_envs):
                    stem = f"{scene:04d}_{i:02d}_{name}"
                    Image.fromarray(rgb[i]).save(dataset / "images" / split / f"{stem}.jpg", quality=95)
                    lines = _yolo_labels(segmentation[i], id_to_labels)
                    (dataset / "labels" / split / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines))
                    count += 1
            print(f"[COLLECT] scene {scene + 1}/{num_scenes}, {count} images", flush=True)
    print(f"[COLLECT] saved {count} images to {dataset}", flush=True)


def _randomize_cubes(
    env: ManagerBasedEnv,
    xy_min: tuple[float, float],
    xy_max: tuple[float, float],
    min_distance: float,
    floating_ratio: float = 0.0,
    keep_out: tuple[tuple[float, float], float] | None = None,
):
    """Scatter the cubes over an area of the table, outside of a circle given by its center and radius.

    Some can float, as if they were held by the gripper.
    """
    low, high = torch.tensor(xy_min, device=env.device), torch.tensor(xy_max, device=env.device)
    placed = []
    for color in COLORS:
        xy = torch.zeros(env.num_envs, 2, device=env.device)
        todo = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        while todo.any():
            sample = low + (high - low) * torch.rand(env.num_envs, 2, device=env.device)
            xy[todo] = sample[todo]
            todo = torch.zeros_like(todo)
            for other in placed:
                todo |= (xy - other).norm(dim=1) < min_distance
            if keep_out is not None:
                todo |= (xy - torch.tensor(keep_out[0], device=env.device)).norm(dim=1) < keep_out[1]
        placed.append(xy)
        floating = torch.rand(env.num_envs, device=env.device) < floating_ratio
        z = franka.CUBE_SIZE / 2 + floating * 0.3 * torch.rand(env.num_envs, device=env.device)
        yaw = 2 * math.pi * torch.rand(env.num_envs, device=env.device)
        axis = torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3)
        position = torch.cat([xy, z.unsqueeze(1)], dim=1) + env.scene.env_origins
        cube = env.scene[f"cube_{color}"]
        cube.write_root_pose_to_sim(torch.cat([position, quat_from_angle_axis(yaw, axis)], dim=1))
        cube.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))


def _yolo_labels(segmentation: np.ndarray, id_to_labels: dict) -> list[str]:
    """Lines of a YOLO label file: class, then center and size of the visible part relative to the image size."""
    height, width = segmentation.shape
    lines = []
    for label_id, label in id_to_labels.items():
        name = label.get("class", "")
        if not name.startswith("cube_"):
            continue
        rows, cols = np.nonzero(segmentation == int(label_id))
        if len(rows) < 40:  # not visible, or almost completely hidden
            continue
        x1, x2, y1, y2 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
        box = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
        lines.append(f"{COLORS.index(name.removeprefix('cube_'))} " + " ".join(f"{value:.6f}" for value in box))
    return lines


def main():
    """Create the environment and run it."""
    env_cfg = franka.FrankaTeleopEnvCfg()
    env_cfg.sim.device = franka.args_cli.device
    env_cfg.seed = args_rule.seed if args_rule.seed is not None else int.from_bytes(os.urandom(3), "little")
    env_cfg.scene.num_envs = 1
    env_cfg.scene.camera_wrist = None  # not used here, and every camera costs time
    if args_rule.collect:
        env_cfg.scene.num_envs = 16
        env_cfg.scene.env_spacing = 12.0  # the cameras must not see the cubes of the other environments
        for color in COLORS:
            getattr(env_cfg.scene, f"cube_{color}").spawn.semantic_tags = [("class", f"cube_{color}")]
        for name in franka.CAMERAS:
            camera = getattr(env_cfg.scene, name)
            camera.data_types = [*camera.data_types, "semantic_segmentation"]
            camera.colorize_semantic_segmentation = False
    env = ManagerBasedEnv(cfg=env_cfg)
    env.reset()
    if args_rule.collect:
        collect(env, args_rule.collect)
    else:
        run_task(env)
    env.close()


if __name__ == "__main__":
    main()
    franka.simulation_app.close()
