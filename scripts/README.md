# Experiment scripts

`run_pair_level_cv.py` runs the original five-fold pair-level cross-validation workflow. `run_sensitivity_analysis.py` evaluates the configured number of graph-convolution layers, reports mean AUC/AUPR, and creates a plot in the current working directory. `preprocess.py` contains the supplied preprocessing utility and should be run only after checking its input/output paths for a new dataset.

Examples:

```bash
python -m scripts.run_pair_level_cv --help
python -m scripts.run_pair_level_cv --n_epoch 200 --n_layer 2
python -m scripts.run_sensitivity_analysis --help
python -m scripts.preprocess --help
```

The full training commands can require a GPU and substantial time. The scripts use the processed files in `data/processed/dc-data/data4/` through the project-relative path helper in `src/kgcdr/paths.py`. The YAML files in `configs/` document the defaults but are not parsed by these scripts.
