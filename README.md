# KGCDR: Knowledge-Aware Multi-View Learning for Cancer Drug Response Prediction

This repository contains the KGCDR implementation and the processed response and knowledge-graph files supplied with the project. KGCDR combines drug and cell-line views with knowledge-graph propagation for cancer drug-response prediction.

> **Archive status.** This is an organized research-code archive. The supplied project did not include a complete data-provenance record, preprocessing log, pinned lockfile, or pretrained checkpoints. Those items should be added before a public release or a permanent Zenodo deposit.

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Data](#data)
- [Configuration and reproducibility](#configuration-and-reproducibility)
- [Expected outputs](#expected-outputs)
- [Known limitations](#known-limitations)
- [Citation](#citation)
- [License](#license)

## Repository layout

```text
KGCDR_archive/
├── data/
│   ├── README.md
│   └── processed/dc-data/       # response and KG files used by the loader
├── src/
│   └── kgcdr/
│       ├── __init__.py
│       ├── paths.py             # project-root and data-path definitions
│       ├── data_loader_cv.py    # loading, splitting, and KG triple sets
│       ├── model.py             # KGCDR model
│       ├── decoder.py           # MLP prediction decoder
│       └── train_cv.py          # training and evaluation loop
├── scripts/
│   ├── README.md
│   ├── __init__.py
│   ├── run_pair_level_cv.py     # five-fold pair-level cross-validation
│   ├── run_sensitivity_analysis.py
│   └── preprocess.py            # legacy preprocessing utility
├── configs/
│   ├── README.md
│   ├── pair_level_cv.yaml       # documented CV defaults
│   └── sensitivity_analysis.yaml
├── checkpoints/.gitkeep         # placeholder; no checkpoint is distributed
├── CITATION.cff
├── environment.yml
├── requirements.txt
├── LICENSE
└── .gitignore
```



## Installation

### Conda

```bash
conda env create -f environment.yml
conda activate kgcdr
```

### pip

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the local CUDA runtime. If CUDA is unavailable, the model falls back to CPU during initialization.

## Quick start

Run these commands from the repository root. The first command in each pair checks the available arguments without starting training.

```bash
python -m scripts.run_pair_level_cv --help
python -m scripts.run_pair_level_cv --n_epoch 200 --n_layer 2

python -m scripts.run_sensitivity_analysis --help
python -m scripts.run_sensitivity_analysis
```

The full experiments can require substantial time and GPU memory. Do not start them as an installation test; first verify the environment with the `--help` commands and a small, explicitly configured run.

## Data

The active loader reads the following files from `data/processed/dc-data/data4/`:

| File | Role |
| --- | --- |
| `data_4.npy` | Binary response-pair array loaded preferentially. |
| `data_4.txt` | Text form of the response-pair array. |
| `data_4.csv` | Human-readable tabular form of the response data. |
| `kg-id-sub1.npy` | Binary integer-indexed KG triples loaded preferentially. |
| `kg-id-sub1.txt` | Text form of the KG triples. |
| `sub-未知dc.txt` | Auxiliary KG-related text file retained from the supplied project; its provenance and encoding need confirmation before public release. |

The parent directory also contains `ratings_final.txt` and `kg_final.txt`. In the supplied archive these are empty legacy placeholders; the active inputs are the `data4` files above. See [`data/README.md`](data/README.md) for the complete file description and release checklist.

## Configuration and reproducibility

The current command-line defaults are recorded in [`configs/pair_level_cv.yaml`](configs/pair_level_cv.yaml) and [`configs/sensitivity_analysis.yaml`](configs/sensitivity_analysis.yaml): 200 epochs, batch size 32, two KG layers, learning rate 0.004, L2 weight `1e-4`, embedding dimension 64, triple-set sizes 40/128/40/128, `concat` aggregation, five folds, and fold `random_state=42`. When randomization is disabled, the supplied scripts use NumPy seed 304 and PyTorch seed 2018.

The repository-relative path helper means commands can be launched from the repository root without copying data into a working directory. The current scripts accept command-line arguments; the YAML files document settings but are not parsed automatically. No pretrained checkpoint is distributed, and generated plots, logs, and weights are intentionally not versioned.

## Expected outputs

The pair-level script reports fold-level test AUC, AUPR, F1, and accuracy in the terminal. The sensitivity script reports mean AUC and AUPR for each tested layer count and generates a sensitivity plot in the current working directory. Before publication, redirect logs and plots to a separately documented output location and record the exact command used.

## Known limitations

- The supplied project does not include complete GDSC/CCLE provenance, license information, preprocessing parameters, or a dependency lockfile.
- The data-processing utility is retained for reference and has not been validated against a fresh external dataset in this archive.
- The repository contains processed files but no pretrained checkpoints.
- Full training was not run as part of archive validation; validation covered compilation, command-line help, data loading, and model initialization.

## Citation

Please cite the associated KGCDR manuscript and this software archive. Author metadata and the corresponding author ORCID are recorded in [`CITATION.cff`](CITATION.cff). Do not add a DOI until one has been assigned.

## License

This archive is released under the MIT License. See [`LICENSE`](LICENSE).
