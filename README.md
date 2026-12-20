# Camera focus-point losses

This repository tests whether the geometry of a camera’s viewing rays improves camera matching. Hard compares four virtual 3D corner points from a predicted camera with their counterparts from a target camera. Soft adds the difference between their ray directions. SoftGrid extends the same loss to neighborhoods around the corners.

- [Focus geometry and loss definitions](documents/METHOD.md) explains the equations, camera conventions, and what the four points capture.
- [Experiments and evidence](documents/EXPERIMENTS.md) maps the code and data flow, interprets the available results, and documents reproducibility issues.
- [گزارش وضعیت چارچوب و انتخاب دیتاست‌ها](documents/FRAMEWORK_STATUS_FA.md) summarizes current benchmark results, dataset suitability, and the next research steps in Persian.
- [Human-view threshold alignment](documents/HUMAN_THRESHOLD_ALIGNMENT.md) explains the perception study, learned metric cutoffs, and how to apply the calibration to saved benchmarks.

## Running the experiments

Use a compatible CUDA, PyTorch, and PyTorch3D environment. The Colab setup script records the CUDA 12.8 setup. The HSSD pipeline also uses `trimesh` and `huggingface_hub` and can download scene files and encoder weights. [Colab setup](scripts/install_colab.sh) · [Requirements](requirements.txt)

```bash
bash scripts/run_all.sh results_fresh
EXP7_GIFS=0 python exp6.py --out results_fresh
python exp8.py --quick --out results_exp8_quick
```

The wrapper runs the sanity checks and Experiments 1–5 on HSSD. The script named `exp6.py` writes Experiment 7 and uses the scene cache and tuning output from the first two experiments. Experiment 8 builds its own procedural rooms and has separate tuning and evaluation stages. Remove `--quick` and use a fresh output directory for its full benchmark.

Use `--out DIR` or `FOCUS_RESULTS` to choose an output directory. The saved reports under `results/` include settings outside the current code grids. Use a fresh output directory to reproduce results with the current settings. [Experiment guide](documents/EXPERIMENTS.md)

## Configurable camera similarity benchmark

```bash
python run_benchmark.py --config configs/kaggle_quick.yaml --out results/benchmark_smoke
python run_benchmark.py --config configs/kaggle_all_metrics.yaml --out results/benchmark_all_metrics
python run_benchmark.py --config configs/kaggle_comprehensive.yaml --out results/benchmark_comprehensive
python run_benchmark.py --config configs/default.yaml --out results/benchmark_full
python run_benchmark.py --config configs/multi_dataset.yaml --intergs-root /path/to/InteriorGS --out results/benchmark_multi
```

Select datasets, metric categories, optimizer objectives, and visualizations in YAML or JSON. The current Kaggle configurations use [configs/thresholds/default.yaml](configs/thresholds/default.yaml) for acceptance cutoffs and pose recovery tolerances. Select a different `thresholds_file` in the experiment YAML or pass `--thresholds`; a new threshold file can inherit the default using `extends: default.yaml`. Each run writes a manifest, resolved configuration, per-dataset CSVs and reports, and cross-dataset comparisons. Use `--strict` to make unavailable selected datasets, metrics, analyses, or optimizers fail the command. Open `cross_dataset_report.html` to navigate the results.

| Configuration | Purpose | Evaluation scenes | Pair budget | Optimization |
| --- | --- | --- | --- | --- |
| `kaggle_quick.yaml` | Fast GPU smoke test | 2 synthetic | 12 | 5 objectives, 4 starts, 80 steps |
| `kaggle_all_metrics.yaml` | Check all 24 registered metrics | 2 synthetic | 24 | 15 objectives, 6 starts, 60 steps |
| `kaggle_comprehensive.yaml` | Broad GPU evaluation and tuning | 4 synthetic, 3 HSSD, optional native InteriorGS | 96 synthetic, 72 HSSD, up to 24 per InteriorGS scene | 15 objectives on meshes, 12 synthetic and 9 HSSD starts, 160 steps |
| `kaggle_hssd_followup.yaml` | Shorter full-checkpoint verification | 3 HSSD; optional 3 native InteriorGS and 4 synthetic | 24 per scene | 15 mesh / 9 native objectives, up to 3 starts per scene, 100 steps |
| `kaggle_dinov3_synth.yaml` | Complete missing synthetic DINOv3 scores with ranking references | 4 synthetic | 96 | Disabled |
| `default.yaml` | Full synthetic experiment | 10 synthetic | 480 | 7 objectives, 30 starts, 300 steps |
| `multi_dataset.yaml` | Cross-dataset experiment | 3 synthetic, 3 HSSD, configured InteriorGS scenes | 90 synthetic, 72 HSSD, up to 24 per InteriorGS scene | 6 objectives, up to 9 starts per dataset, 300 steps |

Pair budgets are upper bounds for the primary pair evaluation. Separability, sensitivity and learning-rate tuning sample additional cameras. The full configurations tune on disjoint scenes. For the broad run, set `DATASETS = ["synth", "hssd", "intergs"]` in the notebook to include native InteriorGS. With `INTERIORGS_ROOT = None`, the notebook downloads only the selected Gaussian scene files and floorplans from Hugging Face. Set `INTERIORGS_DOWNLOAD_SCENES` to choose another evaluation subset, or set `INTERIORGS_ROOT` to an existing dataset directory. The follow-up also downloads two disjoint native tuning scenes, for a total of five scene pairs of PLY and JSON files, and prints their actual on-disk size. Supply disjoint native tuning scenes and enable tuning in the YAML for a tuned comparison. Use `configs/interiorgs_exported.yaml` for static exported RGB/depth/mask pairs. The broad run uses a common depth-alignment reference and includes a multiscale MSE optimizer, gradient diagnostics, paired comparisons, and recovery by initial difficulty.

[Run on Kaggle from VS Code](run_kaggle.ipynb) by connecting the notebook to Kaggle's Jupyter server. The notebook currently uses the 100-step follow-up configuration to prioritize native InteriorGS and HSSD. The earlier synthetic run covers all currently available metrics; add `"synth"` when matching the new checkpoints or completing DINOv3. It continues while DINOv3 authorization is pending, records incomplete metric coverage, fetches a Git branch or commit and displays live stage progress from `run_benchmark.py`. Restore `STRICT = True` after checkpoint access is granted. Use `kaggle_comprehensive.yaml` for the equal-budget broad comparison. Request access to the [DINOv3 checkpoint](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) and, when selected, the [InteriorGS dataset](https://huggingface.co/datasets/spatialverse/InteriorGS). Add a read-capable Hugging Face token from that account as the `HF_TOKEN` Kaggle secret, enable Internet access, and run the notebook. The setup cell checks DINOv3 access and prepares the selected InteriorGS subset before the benchmark. After editing the source locally, publish the desired Git ref or sync the edited files into the remote checkout. See the [benchmark protocol and dataset formats](documents/EXPERIMENTS.md#configurable-benchmark) for setup and interpretation.

The final Kaggle cell creates a downloadable ZIP and embeds numerical outputs in the saved notebook. Archive-enabled configurations preserve deduplicated RGB, masks and depth at scored pairs and optimization checkpoints in the full ZIP; the embedded numerical ZIP contains the references and scores. Download the full ZIP before the GPU session ends to replay missing RGB metrics without rendering again. The follow-up logs all selected metrics at steps 0, 1, 5, 10, 25, 50, 75 and 100 and logs camera parameters, pose errors and objectives at every step. Checkpoint perceptual scoring is batched after camera optimization to reduce encoder transfers and GPU scene residency. `execution_status.json` records coverage, exit status and rasterizer-overflow warnings, `benchmark.log.txt` preserves the full log, and `stage_timings.csv` reports elapsed time by stage. HSSD uses CPU scene assembly, one-camera optimization batches and overflow-safe raster bins. One perceptual encoder at a time resides on the GPU. The shared `--cache-dir` permits fresh run directories with reusable render and embedding caches. After saving the notebook in VS Code, extract the numerical results with `python scripts/extract_kaggle_results.py run_kaggle.ipynb results/kaggle_run`.

To score a newly available RGB metric on an extracted full results archive, use a fresh destination:

```bash
python -m scripts.replay_rgb_metrics --run results/extracted_full --out results/replayed_dinov3 --metrics DINOv3
```

The replay writes updated score tables and numerical summaries without modifying the original results. It requires the selected metric weights but no scene dataset or renderer.
