# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect demonstrations for a vision-language-action model (VLA). The demonstrator is the robot of ``rule_base.py``.

.. code-block:: bash

    # record 200 successful demonstrations. Running it again adds more.
    ./isaaclab.sh -p scripts/__custom__/vla_collect.py --episodes 200 --headless

Every episode shows one task, e.g. "pick up the red cube", in a random scene. The arm starts at a random pose above the
table and ends with the lifted cube. Only successful episodes are saved, one HDF5 file each:

* attributes ``task`` (the instruction), ``color`` and ``fps``
* ``images/<camera>``: JPEG files, one per frame
* ``state/ee_pose``: x, y, z, qw, qx, qy, qz of the end-effector in the robot base frame
* ``state/gripper_width`` (m) and ``state/joint_pos`` (7 arm joints, 2 fingers)
* ``action``: target end-effector pose (as above), then gripper (1 open, -1 close). This is the action of the environment
  in ``franka.py``, to be applied until the next frame.
* ``initial/cube_<color>`` and ``initial/joint_pos``: the start of the episode, to replay it
"""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description="Collect demonstrations for a VLA.")
parser.add_argument("--episodes", type=int, default=10, help="Number of successful episodes to add.")
parser.add_argument(
    "--output",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "logs" / "franka_vla" / "raw",
    help="Directory of the episodes.",
)
args_collect, _other_args = parser.parse_known_args()

# importing rule_base parses the remaining arguments, e.g. --seed and --headless, and launches the simulator
sys.argv = [sys.argv[0], *_other_args]
import rule_base  # noqa: E402

"""Rest everything follows."""

import os
import time

import cv2
import franka
import h5py
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedEnv

CAMERAS = (*franka.CAMERAS, franka.WRIST_CAMERA)
"""Recorded cameras."""

START_MIN, START_MAX = (0.3, -0.2, 0.3), (0.5, 0.2, 0.5)
"""Range of the end-effector position at the start of an episode (m)."""

LIFT_HEIGHT = 0.1
"""An episode is successful if the cube is lifted at least this high (m)."""


class Demonstrator(rule_base.PickAndPlace):
    """Rule-based robot whose motions can be recorded."""

    def __init__(self, env: ManagerBasedEnv):
        render_interval = env.cfg.sim.render_interval
        super().__init__(env)
        env.cfg.sim.render_interval = render_interval  # the images are needed all the time
        self._render_interval = render_interval
        self.fps = round(1.0 / (render_interval * env.physics_dt))
        self._frames = None

    def step(self):
        """Do one step. While recording, save a frame for each rendered image."""
        # record right after rendering, so that the images and the robot state belong together
        if self._frames is not None and self._env._sim_step_counter % self._render_interval == 0:
            self._frames.append(self._observation())
        super().step()
        if self._frames:
            # the last command before the next frame
            self._frames[-1]["action"] = self._target.action(self._gripper)[0].cpu().numpy()

    def demonstrate(self, color: str) -> tuple[list[dict], dict] | None:
        """Pick up a cube in a new random scene. Returns the frames and the start of the episode if successful."""
        self.scatter()
        light = sim_utils.get_current_stage().GetPrimAtPath("/World/Light").GetAttribute("inputs:intensity")
        light.Set(float(np.random.uniform(2000.0, 4000.0)))
        pose = self._observe(color)
        if pose is None:
            return None
        low, high = (torch.tensor([value], device=self._env.device) for value in (START_MIN, START_MAX))
        self._move_to(low + (high - low) * torch.rand_like(low), 0.0, rule_base.FAST)
        self._wait(0.5)

        cubes = [f"cube_{name}" for name in rule_base.COLORS]
        initial = {name: self._env.scene[name].data.root_state_w[0].cpu().numpy() for name in cubes}
        initial["joint_pos"] = self._robot.data.joint_pos[0].cpu().numpy()
        self._frames = []
        picked = self._pick(*pose)
        self._wait(0.4)  # show that the cube is held
        frames, self._frames = self._frames, None

        # use the true poses: a wrong episode would teach the model something wrong
        final = {name: self._env.scene[name].data.root_pos_w[0].cpu().numpy() for name in cubes}
        lifted = final[f"cube_{color}"][2] > LIFT_HEIGHT
        others_moved = any(
            np.linalg.norm(final[name] - initial[name][:3]) > 0.01 for name in cubes if name != f"cube_{color}"
        )
        return (frames, initial) if picked and lifted and not others_moved else None

    def _observation(self) -> dict:
        position, quat = self._target.current_pose()
        joint_pos = self._robot.data.joint_pos[0]
        images = {}
        for name in CAMERAS:
            rgb = franka.camera_images(self._env, name)[0][0].cpu().numpy()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            images[name] = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].flatten()
        return {
            "images": images,
            "ee_pose": torch.cat([position[0], quat[0]]).cpu().numpy(),
            "gripper_width": joint_pos[self._finger_ids].sum().item(),
            "joint_pos": joint_pos.cpu().numpy(),
        }


def save_episode(path: Path, color: str, fps: int, frames: list[dict], initial: dict):
    """Write an episode to a file."""
    temporary = path.with_suffix(".tmp")  # an interrupted run must not leave half an episode
    with h5py.File(temporary, "w") as file:
        file.attrs["task"] = f"pick up the {color} cube"
        file.attrs["color"] = color
        file.attrs["fps"] = fps
        for name in CAMERAS:
            images = file.create_dataset(f"images/{name}", (len(frames),), dtype=h5py.vlen_dtype(np.uint8))
            for i, frame in enumerate(frames):
                images[i] = frame["images"][name]
        for key in ("ee_pose", "gripper_width", "joint_pos"):
            file[f"state/{key}"] = np.array([frame[key] for frame in frames], dtype=np.float32)
        file["action"] = np.array([frame["action"] for frame in frames], dtype=np.float32)
        for key, value in initial.items():
            file[f"initial/{key}"] = value
    os.replace(temporary, path)


def collect(env: ManagerBasedEnv):
    """Record episodes until enough of them were successful."""
    args_collect.output.mkdir(parents=True, exist_ok=True)
    existing = [int(path.stem.split("_")[1]) for path in args_collect.output.glob("episode_*.hdf5")]
    first = max(existing, default=-1) + 1
    saved = attempts = 0
    start_time = time.time()
    try:
        with torch.inference_mode():
            demonstrator = Demonstrator(env)
            while saved < args_collect.episodes:
                index = first + saved
                color = rule_base.COLORS[index % len(rule_base.COLORS)]  # as many episodes of each color
                attempts += 1
                episode = demonstrator.demonstrate(color)
                if episode is None:
                    print(f"[COLLECT] {color}: failed, not saved", flush=True)
                    continue
                save_episode(args_collect.output / f"episode_{index:06d}.hdf5", color, demonstrator.fps, *episode)
                saved += 1
                average = (time.time() - start_time) / saved
                print(
                    f"[COLLECT] episode {index}: {color}, {len(episode[0])} frames. {saved}/{args_collect.episodes}"
                    f" saved, {attempts} attempts, {average:.1f} s per episode",
                    flush=True,
                )
    except rule_base.AppClosed:
        pass
    print(f"[COLLECT] episodes are in {args_collect.output}", flush=True)


def main():
    """Create the environment and collect the episodes."""
    env_cfg = franka.FrankaTeleopEnvCfg()
    env_cfg.sim.device = franka.args_cli.device
    env_cfg.scene.num_envs = 1
    seed = rule_base.args_rule.seed
    env_cfg.seed = seed if seed is not None else int.from_bytes(os.urandom(3), "little")
    env = ManagerBasedEnv(cfg=env_cfg)
    env.reset()
    collect(env)
    env.close()


if __name__ == "__main__":
    main()
    franka.simulation_app.close()
