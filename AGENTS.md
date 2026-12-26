# Project guidance

## Goal

Evaluate whether four-point camera losses (Hard, Soft, and SoftGrid) recover a target camera effectively. Compare camera pose and convergence, rendered-view similarity, and 2D instance-mask overlap. Treat camera recovery as the primary goal and view similarity as complementary evidence.

Start with [the method](documents/METHOD.md) and [the experiment guide](documents/EXPERIMENTS.md). Cameras use a camera-to-world rotation `R` and a world-space camera center `t`. The current recovery experiments fit one focal length and use a fixed principal point. Keep these conventions consistent across losses, renderers, and dataset adapters.

## Metrics and interpretation

- Report rotation error in degrees, translation error with units, and absolute log-focal error. Pose success requires all three errors to be below their configured thresholds. Specify whether convergence means the first successful step or the first step after which success persists through the end.
- `instance_metrics.py` compares masks using instance mIoU, Dice, and micro-IoU. Positive IDs must identify the same object in both views. The value `0` is background, and `-1` is void. Pixels marked void in either view are excluded from both.
- PE and DINO cosine similarities measure agreement between RGB embeddings. Use pose errors for camera-parameter accuracy and mask metrics for pixel overlap.
- Compare methods on the same scenes, frames, initial cameras, and checkpoints. Report the dataset and split, scene and sample counts, optimization steps, learning rates, thresholds, loss settings, and metric directions. For comparative claims, tune on scenes separate from evaluation. Use smoke tests to verify that the pipeline runs.

- Select framework threshold settings with `thresholds_file`; the current Kaggle default is `configs/thresholds/default.yaml`. Use the resolved configuration for reproducibility and preserve existing legacy experiment defaults.
- Human-view acceptability saved by `scripts.run_human_alignment` uses the independently rated study stimuli. Keep its threshold profiles separate from pose recovery and independent separability reference labels. Treat single-scene or incomplete-rater calibration as preliminary and retain held-out block and participant validation.
- In the human-aligned metric-selection subtask, first select and validate the evaluation metric by its agreement with independently collected human ratings of the same view pairs. Use ordinal ranking agreement for graded similarity, and acceptance AUC and held-out balanced accuracy for calibrated decisions. Only then compare optimizer outputs on common targets, initial cameras and checkpoints using the selected metric. Keep selection independent of which loss benefits. Treat depth, IoU, Dice and pose metrics as complementary references; agreement with those references is not evidence of human agreement by itself. A single-room pilot is exploratory until validated on new scenes or rated optimization outputs.

## Experiments

- `scripts/run_all.sh` runs sanity checks and Experiments 1–5 on HSSD. `exp6.py` writes Experiment 7 and reads the earlier caches. Experiment 8 builds its own procedural rooms and has separate tuning and evaluation stages.
- `exp9_trajectory.py` evaluates generated paths in procedural rooms from `synth_scene.py`. Scene numbers are deterministic seeds. Optimization fits each frame independently and scores the starting and final cameras. Use `--preview` to save a GIF and midpoint PNG with RGB views and instance masks. The Kaggle workflow is in `camera_focus_kaggle.ipynb`.
- `run_benchmark.py` and `run_kaggle.ipynb` run the configurable evaluation framework in `eval_framework/` and `experiments/`. InteriorGS supports exported pairs and native Gaussian rendering with CUDA, gsplat and gsply. Native scenes provide depth and RGB; exact instance-mask evaluation requires aligned exported masks. The notebook archives numerical and visual results. For archive-enabled runs, retain the full ZIP with `scored_views/` as well as the embedded numerical archive. Report the exact checkpoint schedule and use `scripts.replay_rgb_metrics` for rendering-free evaluation of missing RGB metrics on the archived views.
- For HSSD, verify scene coverage, `scene_render_metadata`, zero coarse rasterizer bin-overflow warnings and complete disjoint tuning before interpreting rendered-view comparisons. The follow-up config bounds starts per room and optimization batches. Compare methods within the same step budget.
- Check the manifest coverage and notebook `execution_status.json` before reporting a complete run. The archive is available even when validation is incomplete. Use `stage_timings.csv` and the full benchmark log for performance investigations.
- For unattended Kaggle runs, keep `RUN_NAME` and the source revision fixed. `run_benchmark.py --resume` saves completed work in `checkpoints/` and refuses a different resolved configuration. Completed paired scenes, sensitivity/separability stages, tuning trials, and optimization loss/scene batches can be reused. An interrupted individual optimizer batch starts again from its original camera. Partial CSVs are explicitly named `*.partial.csv`; deferred perceptual scores may be missing until their scoring stage completes. Stage timings on a resumed run measure the current invocation; saved optimizer batch times are preserved.
- The detached Kaggle worker writes logs, status, and a numerical archive during the run, then creates the full ZIP on exit. Keep Kaggle file persistence enabled. A private, user-configured `BACKUP_HF_REPO` with a separate write-enabled `HF_BACKUP_TOKEN` can protect numerical results if the Kaggle filesystem is lost. Resume checkpoints must come from the trusted run and be kept with its scored-view files. A numerical archive alone is sufficient for analysis of its recorded scores, but cannot resume optimization.
- Use a fresh output directory for new runs and record the resolved configuration alongside the results. Bump `LOSS_VERSION` in `config.py` when changing a shared loss formula. Keep generated outputs, caches, and Kaggle bundles out of source commits unless the user explicitly requests them.

## Verification

- Run the repository tests with `python3 -m pytest -q tests`. The mask metrics and framework tests can run on CPU. When collecting the Kaggle source copy too, use `python3 -m pytest -q --import-mode=importlib` to handle the duplicate test filename.
- Live mesh rendering requires CUDA with compatible PyTorch and PyTorch3D builds. The camera-loss optimizer and mock-renderer tests also run on CPU. For changes to the optimization workflow, verify the corresponding entry point with optimization enabled. Report whether verification used a GPU run, a CPU test, or saved output.

## Git workflow

- Never execute `git add`, `git commit`, or push changes. The user handles staging and commits.
- Group commits by logical change. Keep the implementation, tests, and configuration needed for one change together. Keep each commit reviewable on its own and order dependent commits after their prerequisites.
- After each completed change, provide a `git add -- <paths>` command scoped to the relevant files and a `git commit -m "..."` command with a concise, descriptive message.
