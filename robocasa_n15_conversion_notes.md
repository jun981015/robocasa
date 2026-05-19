# RoboCasa Kitchen PnP to Isaac-GR00T N1.5 Notes

## Purpose

This directory contains two helper files that were added on top of the original Isaac-GR00T codebase:

- `convert_robocasa_to_groot_lerobot_v21.py`
- `robocasa_n15_data_config.py`

These are not training scripts. The actual training code remains the original Isaac-GR00T script:

- `/home/junhyeong/workspace/Isaac-GR00T/scripts/gr00t_finetune.py`

The goal of the added files is:

1. convert RoboCasa HDF5 demos into a LeRobot v2.1 style dataset that Isaac-GR00T `n1.5-release` can read
2. define a custom data configuration so GR00T uses the desired video, state, action, and language keys

## File 1: `convert_robocasa_to_groot_lerobot_v21.py`

### What it does

This script reads RoboCasa HDF5 files and writes one converted dataset per task under `groot_lerobot_v21/`.

Example output layout:

```text
groot_lerobot_v21/
  PnPCabToCounter/
    meta/
      info.json
      modality.json
      tasks.jsonl
      episodes.jsonl
      stats.json
    data/chunk-000/episode_000000.parquet
    videos/chunk-000/observation.images.robot0_agentview_left/episode_000000.mp4
    videos/chunk-000/observation.images.robot0_agentview_right/episode_000000.mp4
    videos/chunk-000/observation.images.robot0_eye_in_hand/episode_000000.mp4
```

### Why this script exists

Isaac-GR00T `n1.5-release` expects a LeRobot-compatible dataset with metadata files such as:

- `meta/info.json`
- `meta/modality.json`
- `meta/tasks.jsonl`
- `meta/episodes.jsonl`

The original RoboCasa HDF5 files do not match that format directly, so this script bridges the schema gap.

### Key conversion decisions

- Export split: use `50_demos`, not `train`
  - reason: the original `train` mask contains missing demo references in several tasks
  - `50_demos` is the clean split containing 50 real episodes for every Kitchen PnP task
- Images:
  - `robot0_agentview_left_image`
  - `robot0_agentview_right_image`
  - `robot0_eye_in_hand_image`
  - each episode is written as mp4 per camera
- State:
  - selected observation keys are concatenated into a single `observation.state` vector
- Action:
  - use the full 12D RoboCasa action
  - layout:
    - 3D end-effector position
    - 3D end-effector rotation
    - 1D gripper
    - 4D base
    - 1D control mode
- Language:
  - use per-episode language from `ep_meta["lang"]`

### State keys used

The following observation keys are packed into `observation.state` and also described in `meta/modality.json`:

- `state.gripper_qpos`
- `state.base_position`
- `state.base_rotation`
- `state.end_effector_position_relative`
- `state.end_effector_rotation_relative`
- `state.gripper_qvel`
- `state.end_effector_position_absolute`
- `state.end_effector_rotation_absolute`
- `state.joint_position`
- `state.joint_position_cos`
- `state.joint_position_sin`
- `state.joint_velocity`

Total state dimension: 53

### Action layout used

The action vector is stored as one 12D tensor and also annotated by sub-ranges:

- `action.eef_position`: 3
- `action.eef_rotation`: 3
- `action.gripper`: 1
- `action.base`: 4
- `action.control_mode`: 1

Total action dimension: 12

### Important implementation points

- `infer_demo_names(...)`
  - reads the desired split from `mask/<split>`
  - filters out nonexistent demos if a mask entry is stale
- `build_modality_meta()`
  - writes sub-key range metadata for state and action
- `write_video(...)`
  - encodes videos as H.264 with `yuv420p`
- per-task export
  - each RoboCasa task becomes its own standalone LeRobot dataset

## File 2: `robocasa_n15_data_config.py`

### What it does

This file defines a custom Isaac-GR00T data config class:

- `RobocasaKitchenPnPDataConfig`

It tells the GR00T training pipeline which modalities to load and how to transform them.

### Modalities configured

- Video:
  - `video.robot0_agentview_left`
  - `video.robot0_agentview_right`
  - `video.robot0_eye_in_hand`
- State:
  - the 12 state keys listed above
- Action:
  - `action.eef_position`
  - `action.eef_rotation`
  - `action.gripper`
  - `action.base`
  - `action.control_mode`
- Language:
  - `annotation.human.action.task_description`

### Transform pipeline

The transform stack does the following:

1. convert videos to tensors
2. crop and resize videos to `224 x 224`
3. apply color jitter
4. normalize state and action with `min_max`
5. concatenate selected keys into the GR00T input format
6. pad to GR00T limits with `max_state_dim=128`, `max_action_dim=32`

### Why a custom config is needed

The default configs in Isaac-GR00T do not know this RoboCasa-specific state/action key layout. This config makes the converted dataset usable without modifying the upstream training code.

## Current dataset that was exported

The converted dataset root is:

- `/home/junhyeong/workspace/robocasa/datasets/v0.1/single_stage/kitchen_pnp/groot_lerobot_v21`

Each of the 7 Kitchen PnP tasks was exported with 50 episodes from `50_demos`.

## How to use on `junhyeong50`

### Uploaded paths

- original HDF5 files:
  - `~/data/robocasa`
- converted LeRobot dataset:
  - `~/data/robocasa_lerobot`
- helper scripts and this note:
  - `~/Value/robocasa`

### Suggested training invocation

If running from the directory that contains `robocasa_n15_data_config.py`, a typical command is:

```bash
cd ~/Value/robocasa
conda run -n <env_name> python ~/workspace/Isaac-GR00T/scripts/gr00t_finetune.py \
  --dataset-path ~/data/robocasa_lerobot/PnPCabToCounter \
  --data-config robocasa_n15_data_config:RobocasaKitchenPnPDataConfig \
  --embodiment_tag new_embodiment \
  --output-dir ~/tmp/gr00t_robocasa_pnp
```

If the working directory is different, ensure `~/Value/robocasa` is on `PYTHONPATH` so the custom data config module can be imported.

## Summary

- training code is still the original Isaac-GR00T code
- `convert_robocasa_to_groot_lerobot_v21.py` converts RoboCasa HDF5 into LeRobot v2.1 style data
- `robocasa_n15_data_config.py` teaches GR00T how to read the converted RoboCasa modalities
- the conversion uses the full 12D RoboCasa action and the selected 12 state groups
