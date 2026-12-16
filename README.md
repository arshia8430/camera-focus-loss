# Camera focus-point losses

This repository tests whether the geometry of a camera’s viewing rays improves camera matching. Hard compares four virtual 3D corner points from a predicted camera with their counterparts from a target camera. Soft adds the difference between their ray directions. SoftGrid extends the same loss to neighborhoods around the corners.

- [Focus geometry and loss definitions](documents/METHOD.md) explains the equations, camera conventions, and what the four points capture.
- [Experiments and evidence](documents/EXPERIMENTS.md) maps the code and data flow, interprets the available results, and documents reproducibility issues.

## Running the experiments

Use a compatible CUDA, PyTorch, and PyTorch3D environment. The Colab setup script records the CUDA 12.8 setup. The HSSD pipeline also uses `trimesh` and `huggingface_hub` and can download scene files and encoder weights. [Colab setup](scripts/install_colab.sh) · [Requirements](requirements.txt)

```bash
bash scripts/run_all.sh results_fresh
EXP7_GIFS=0 python exp6.py --out results_fresh
python exp8.py --quick --out results_exp8_quick
```

The wrapper runs the sanity checks and Experiments 1–5 on HSSD. The script named `exp6.py` writes Experiment 7 and uses the scene cache and tuning output from the first two experiments. Experiment 8 builds its own procedural rooms and has separate tuning and evaluation stages. Remove `--quick` and use a fresh output directory for its full benchmark.

Use `--out DIR` or `FOCUS_RESULTS` to choose an output directory. The saved reports under `results/` include settings outside the current code grids. Use a fresh output directory to reproduce results with the current settings. [Experiment guide](documents/EXPERIMENTS.md)
