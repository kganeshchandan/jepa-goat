# JEPA GOAT

Lightweight 2D data-collection environment for future JEPA experiments.

The first milestone is a tiny Pygame task:

- Human controls a circular probe with arrow keys.
- The probe pushes and rotates a solid T-shaped object.
- Each episode randomizes the solid T and hollow T target position/rotation.
- The goal is to move the solid T onto the hollow T target.
- Each episode saves rendered frames, actions, probe state, object position/velocity/rotation, target state, and metadata.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Collect Human Episodes

```bash
.venv/bin/python scripts/play_collect.py
```

Controls:

- Click `Start` or press `Space` to start recording a demonstration.
- Use arrow keys to move the probe.
- Click `Reset Env` or press `R` to discard/reset the current environment. If recording, the current episode is finalized with status `reset`.
- When success is reached, the episode is saved and the environment resets for the next demonstration.
- Reset, quit, or max-step episodes are discarded and are not kept.

The live window has a control/status panel below the game scene. Saved frames contain only
the clean scene at `GameConfig.width x GameConfig.height`; buttons and stats are not recorded.
The live probe trajectory is also display-only and is not saved into episode frames.

Useful options:

```bash
.venv/bin/python scripts/play_collect.py --max-steps 1800 --out-dir data
.venv/bin/python scripts/play_collect.py --no-save-frames
.venv/bin/python scripts/play_collect.py --run-id test_run
.venv/bin/python scripts/play_collect.py --episode-prefix demo
.venv/bin/python scripts/play_collect.py --headless --auto-start --max-steps 10
```

Episode output:

```text
data/<collection_run_id>/
  run.json
  episodes/<episode_id>/
    episode.json
    steps.jsonl
    frames/frame_000000.png
```

`run.json` stores the collection config, physics settings, success tolerances, and API notes
for later model-controlled play.

## Replay An Episode

```bash
.venv/bin/python scripts/replay_episode.py data/<collection_run_id>/episodes/<episode_id>
```

## Smoke Check

This runs a tiny headless collection pass and verifies that frames and JSONL rows match:

```bash
.venv/bin/python scripts/smoke_collect.py
```
