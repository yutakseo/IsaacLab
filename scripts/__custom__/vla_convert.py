# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

r"""Convert the demonstrations of ``vla_collect.py`` to a LeRobot dataset, to train e.g. SmolVLA.

This does not run in the Python of Isaac Sim but in an environment of its own, since LeRobot needs other versions of
numpy and PyTorch. To install it (cu128 fits NVIDIA drivers from version 570):

.. code-block:: bash

    apt-get update && apt-get install -y --no-install-recommends ffmpeg
    curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin sh
    uv venv --python 3.12 /opt/lerobot
    uv pip install --python /opt/lerobot/bin/python --torch-backend cu128 "lerobot[smolvla,training]==0.7.1" h5py
    # the CUDA build of torchcodec needs more NVIDIA libraries, the one from PyPI decodes the videos on the CPU
    uv pip install --python /opt/lerobot/bin/python --index-url https://pypi.org/simple --no-deps \
        --reinstall-package torchcodec torchcodec==0.11.1

Usage:

.. code-block:: bash

    /opt/lerobot/bin/python scripts/__custom__/vla_convert.py              # convert all episodes
    /opt/lerobot/bin/python scripts/__custom__/vla_convert.py --overwrite  # again, after collecting more

The gripper always points straight down, so its orientation is reduced to the yaw. (The other parts of the quaternion are
constant, and normalizing them for the training would only amplify noise.) Each frame has:

* ``observation.images.<camera>``: top, front, side and wrist
* ``observation.state``: x, y, z (m), yaw (rad) of the end-effector in the robot base frame, gripper width (m)
* ``action``: target x, y, z, yaw, then gripper (1 open, -1 close)

:func:`yaw_to_quat` turns the yaw back into the quaternion for the action of the environment in ``franka.py``.
"""

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "logs" / "franka_vla"
CAMERAS = ("top", "front", "side", "wrist")
STATE_NAMES = ["x", "y", "z", "yaw", "gripper_width"]
ACTION_NAMES = ["x", "y", "z", "yaw", "gripper"]

MAX_TILT = np.deg2rad(3.0)
"""Largest accepted angle between the gripper and the vertical (rad)."""


def quat_to_yaw(quat: np.ndarray) -> np.ndarray:
    """Yaw of downward-pointing gripper orientations (N, 4), as w, x, y, z. Zero is the quaternion (0, 1, 0, 0)."""
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    tilt = 2.0 * np.arcsin(np.clip(np.hypot(quat[:, 0], quat[:, 3]), 0.0, 1.0))
    if tilt.max() > MAX_TILT:
        raise ValueError(f"The gripper is tilted by {np.rad2deg(tilt.max()):.1f} degrees, the yaw is not enough.")
    # q and -q are the same orientation
    sign = np.where(quat[:, 1] < 0.0, -1.0, 1.0)
    return 2.0 * np.arctan2(sign * quat[:, 2], sign * quat[:, 1])


def yaw_to_quat(yaw: np.ndarray) -> np.ndarray:
    """Inverse of :func:`quat_to_yaw`, for a gripper that points straight down."""
    zero = np.zeros_like(yaw)
    return np.stack([zero, np.cos(yaw / 2.0), np.sin(yaw / 2.0), zero], axis=-1)


def convert(raw_dir: Path, output: Path, max_episodes: int | None = None):
    """Write all episodes in a directory to a new dataset."""
    os.environ.setdefault("SVT_LOG", "1")  # only errors of the video encoder
    import av
    import cv2
    import datasets
    import h5py
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    paths = sorted(raw_dir.glob("episode_*.hdf5"))[:max_episodes]
    if not paths:
        raise SystemExit(f"There are no episodes in {raw_dir}. Collect some with vla_collect.py.")
    with h5py.File(paths[0]) as file:
        fps = int(file.attrs["fps"])
        shape = cv2.imdecode(file["images/camera_top"][0], cv2.IMREAD_COLOR).shape

    features = {
        f"observation.images.{name}": {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
        for name in CAMERAS
    }
    features["observation.state"] = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES}
    features["action"] = {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES}

    dataset = LeRobotDataset.create(
        repo_id="local/franka_cubes",
        root=output,
        fps=fps,
        features=features,
        robot_type="franka_panda",
        # encode while adding frames, and wait for the encoder instead of dropping frames
        streaming_encoding=True,
        encoder_drop_on_full=False,
        encoder_threads=2,
    )
    # LeRobot resets the log level of the video library after each episode, which would show all its messages
    av.logging.restore_default_callback = lambda: None
    av.logging.set_level(av.logging.ERROR)
    datasets.disable_progress_bars()
    start_time = time.time()
    for i, path in enumerate(paths):
        with h5py.File(path) as file:
            if file.attrs["fps"] != fps:
                raise ValueError(f"{path} has {file.attrs['fps']} fps instead of {fps}.")
            task = file.attrs["task"]
            ee_pose, action = file["state/ee_pose"][:], file["action"][:]
            state = np.column_stack([ee_pose[:, :3], quat_to_yaw(ee_pose[:, 3:]), file["state/gripper_width"][:]])
            action = np.column_stack([action[:, :3], quat_to_yaw(action[:, 3:7]), action[:, 7]])
            images = {name: file[f"images/camera_{name}"][:] for name in CAMERAS}
        for k in range(len(state)):
            frame = {
                f"observation.images.{name}": cv2.cvtColor(cv2.imdecode(jpegs[k], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for name, jpegs in images.items()
            }
            frame["observation.state"] = state[k].astype(np.float32)
            frame["action"] = action[k].astype(np.float32)
            frame["task"] = task
            dataset.add_frame(frame)
        dataset.save_episode()
        average = (time.time() - start_time) / (i + 1)
        print(f"[CONVERT] {i + 1}/{len(paths)} {path.name}: {task}, {len(state)} frames, {average:.1f} s each", flush=True)
    dataset.finalize()


def main():
    parser = argparse.ArgumentParser(description="Convert the collected demonstrations to a LeRobot dataset.")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "raw", help="Directory of the collected episodes.")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "lerobot", help="Directory of the new dataset.")
    parser.add_argument("--max_episodes", type=int, default=None, help="Convert only the first episodes.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the dataset if there is one already.")
    args = parser.parse_args()

    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} exists already. Use --overwrite to replace it.")
        if not (args.output / "meta" / "info.json").exists():
            raise SystemExit(f"{args.output} is not a LeRobot dataset, it is not replaced.")
    # keep the old dataset until the new one is complete
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    convert(args.input, temporary, args.max_episodes)
    if args.output.exists():
        shutil.rmtree(args.output)
    temporary.rename(args.output)
    print(f"[CONVERT] the dataset is in {args.output}", flush=True)


if __name__ == "__main__":
    main()
