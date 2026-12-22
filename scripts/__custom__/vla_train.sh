#!/usr/bin/env bash
# Fine-tune SmolVLA on the dataset of vla_convert.py. Runs in the LeRobot environment described there.
#
#   bash scripts/__custom__/vla_train.sh [output directory] [more options of lerobot-train]
#
# The data loader workers need more shared memory than the 64 MB that docker gives by default (see df -h /dev/shm).
# Without it, add --num_workers=0.
set -euo pipefail

data_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/logs/franka_vla"
output="${1:-$data_dir/train/smolvla}"
shift || true

# the pretrained model has three cameras. The front camera of the dataset is not used.
exec /opt/lerobot/bin/lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --policy.push_to_hub=false \
    --trackio.enable=false \
    --dataset.repo_id=local/franka_cubes \
    --dataset.root="$data_dir/lerobot" \
    --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2", "observation.images.side": "observation.images.camera3"}' \
    --output_dir="$output" \
    --batch_size=32 \
    --num_workers=8 \
    --steps=10000 \
    --save_freq=2000 \
    --log_freq=100 \
    "$@"
