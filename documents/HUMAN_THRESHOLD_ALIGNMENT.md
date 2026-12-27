# Human-view threshold alignment

The human-eye study is a separate perceptual evaluation of the camera-similarity metrics. Each participant compares 200 camera views of the same procedural room with a fixed reference view. The Persian response labels are 1 (فرقی نمی‌بینم), 2 (تغییر کم), 3 (تغییر واضح), and 4 (تغییر خیلی زیاد). The existing `tqf_3d_______________.html` visualizes the translation, rotation and focal-change ratings and estimated boundaries. The actual stimulus generator is `human_eye_test/آزمایش ادراک تغییر دوربین.html`.

## What the thresholds mean

The default definition of perceptually acceptable change includes ratings 1 and 2. The calibration also fits the boundaries for rating 1 alone and ratings 1–3. The four participants' votes are combined per stimulus as the fraction accepting the view. For each metric, its direction determines whether a value below or above the learned cutoff is acceptable. The cutoff maximizes balanced accuracy against the human votes. Entire blocks are held out during validation, and each participant is held out separately when multiple participants are present. Trial bootstrap intervals describe cutoff uncertainty conditional on this study and its participants.

Human-aligned view acceptance complements the existing physical camera-recovery thresholds. The original pose-success criteria (rotation, translation, and focal error) stay meaningful for comparing recovery. The profile also leaves the independent depth/instance reference used by the existing separability experiment intact. Applying a one-room calibration to new datasets is exploratory until it is validated on independent scenes. Region metrics in this study use stable ray-cast primitive IDs (individual scene parts, room background 0), so they require further validation against object-instance masks before transfer.

## Current pilot

The available CSV contains one participant and 200 ratings, with 88/60/34/18 ratings in levels 1/2/3/4. Ten trials contain exactly zero perturbation. Four were rated 1, five were rated 2, and one was rated 3. Catch trials are reported for quality and omitted from the main calibration, with a second analysis including them. The 190 remaining trials contain 139 acceptable and 51 clearly/very changed views under the default definition.

The original HTML renderer was reused to reconstruct every exact RGB stimulus and its camera, using the original 560×420 image and supersampling settings. Metrics use the framework's common 224×224 evaluation size and correctly rescaled intrinsics. Geometry references use center-ray depths and primitive masks; the same 512 back-projected reference surface samples are used for scene-point-dependent metrics. On this single-participant pilot, Soft and SoftGrid have human-acceptance AUC about 0.970 and held-out balanced accuracy about 0.882, versus 0.914 and 0.827 for Hard. Ray-Plucker has AUC 0.978 and held-out balanced accuracy 0.937. The full classical results are in `results/eval_human_alignment_pilot/`. DINO, LPIPS and the other perceptual encoders require their checkpoints and will be added to the same score table.

## Collect the four participant files

Ask all four participants to use the same presentation mode (side-by-side is the current pilot mode) and the same study HTML. Export one CSV per person with distinct filenames. The script checks experiment signatures and every trial's perturbations against the original generator. Different presentation modes are calibrated separately. Participants should complete the actual visual ratings independently.

## Run the calibration

Requires Python with the existing benchmark dependencies and Node.js for the original study renderer. With the saved exact pilot stimuli and metric scores, later participant ratings can be added without re-rendering:

```bash
python -m scripts.run_human_alignment \
  --ratings human_eye_test/*.csv \
  --views results/eval_human_alignment_pilot/stimuli \
  --scores results/eval_human_alignment_pilot/metric_scores.csv \
  --out results/eval_human_alignment_four_raters
```

To add accessible perceptual models without repeating classical scoring (use the same checkpoint configuration and a fresh output directory):

```bash
python -m scripts.run_human_alignment \
  --ratings human_eye_test/*.csv \
  --views results/eval_human_alignment_pilot/stimuli \
  --extend-scores results/eval_human_alignment_pilot/metric_scores.csv \
  --metrics LPIPS DINOv2 DINOv3 CLIP 'SigLIP 2' Clipstral 'Perception Encoder' \
  --out results/eval_human_alignment_all_metrics
```

`--max-acceptable-rating 1`, `2`, or `3` selects the exported decision profile. All three are still reported in `metric_thresholds.csv`. `participant_quality.csv`, `participant_agreement.csv`, `heldout_block_validation.csv`, `heldout_predictions.csv`, `thresholds_including_catch.csv`, and `alignment_side.png` provide the calibration evidence. A profile remains provisional until the configured number of participants complete matching trials.

### Run the 24 metrics with the timm DINOv3 checkpoint

The dedicated [Kaggle notebook](../run_human_alignment_kaggle.ipynb) is the human-study entry point. Upload `human_alignment_rgb_input.zip` as a private Dataset, attach it through **Add Input**, enable a GPU and Internet, and point `GIT_REF` at the matching source revision. The compact bundle contains the study HTML, ratings, the lossless 224×224 RGB pixels used by the scorers, the baseline score table, and its manifest. The notebook also accepts the earlier full bundle. Its RGB-only mode reuses the saved geometry and mask scores, runs a pair-level DINOv3 check, and archives scores, coverage, calibration, plots, and logs.

Use the benchmark model dependencies plus `timm>=1.0.20` in the human-study environment. The optional preset selects the [timm ViT-B/16 checkpoint](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m). It uses the preprocessing published for that checkpoint and compares the first image token (CLS) by cosine similarity. Keep the preset with the results so the timm scores and their thresholds can be identified separately from the Meta Transformers checkpoint.

```bash
python -m scripts.run_human_alignment \
  --ratings human_eye_test/*.csv \
  --views results/eval_human_alignment_pilot/stimuli \
  --extend-scores results/eval_human_alignment_calibrated/metric_scores.csv \
  --config configs/human_alignment_timm.yaml \
  --metrics LPIPS DINOv2 DINOv3 CLIP 'SigLIP 2' Clipstral 'Perception Encoder' \
  --out results/eval_human_alignment_timm
```

The saved stimulus files and 17 classical score columns are reused. The new inference covers 200 trials and the calibration excludes the ten unchanged control trials. Inspect `metric_scoring_status.csv` and confirm each requested metric has 200 finite values in `metric_scores.csv` before reporting full coverage. Reusing an existing finite DINOv3 column requires its encoder configuration to match.

## Apply learned thresholds to saved benchmarks

No additional GPU scene rendering is needed:

```bash
python -m scripts.apply_human_thresholds \
  --run results/eval_existing_benchmark \
  --profile results/eval_human_alignment_four_raters/human_thresholds_side.json \
  --out results/eval_human_aligned_benchmark
```

Alternatively, pass `--human-threshold-profile` to `run_benchmark.py` or set `evaluation.human_threshold_profile` in YAML. This writes human-aligned acceptance decisions and rates per dataset, experiment stage, optimizer and checkpoint, with the original numerical metrics preserved. It validates compatible metric directions, image sizes and encoder settings.

## Select a threshold configuration

The active Kaggle experiment loads [the default threshold file](../configs/thresholds/default.yaml) via `thresholds_file: thresholds/default.yaml`. This file contains the existing physical pose recovery thresholds and reference cutoffs. The learned human metric thresholds are configured separately by `human_threshold_profile`.

After all four participants finish, create `configs/thresholds/human_aligned.yaml`:

```yaml
extends: default.yaml
human_threshold_profile: ../../results/eval_human_alignment_four_raters/human_thresholds_side.json
```

In the experiment YAML, select `thresholds_file: thresholds/human_aligned.yaml`. Alternatively, pass `--thresholds path/to/human_thresholds_side.json` when the experiment already selects the default file. The physical recovery thresholds remain the current defaults unless explicitly overridden. All resolved threshold values are saved in `resolved_config.json`.
