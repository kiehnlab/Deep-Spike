# DeepSpike

DeepSpike is a foundation model based spike sorting pipeline for large-scale neural activity analysis. This release-oriented repository keeps the original algorithm flow and notebook usage intact, while adding a package layout, CLI entry points, configuration templates, and standard run outputs.


## Repository Layout

- `deepspike/`: canonical implementation package
- `configs/base.yaml`: baseline runtime configuration
- `scripts/`: thin helper entry points
- `models/`: pretrained model checkpoints
- `notebooks/`: original notebook workflows
- `runs/`: standard output directory for reproducible runs
- `tables/`: metrics and recording details

## Installation

Install dependencies directly:

```bash
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

After editable install, the `deepspike` command is available:

```bash
deepspike --help
```

## Quick Start

### 1. Full pipeline

```bash
python -m deepspike run --config configs/base.yaml --output runs/example_run --data "PATH_TO_RECORDING" --compare
```

### 2. Preprocess only

```bash
python -m deepspike preprocess --config configs/base.yaml --output runs/example_preprocess --data "PATH_TO_RECORDING"
```

### 3. Encode only

```bash
python -m deepspike encode --config configs/base.yaml --output runs/example_encode --data "PATH_TO_RECORDING" --model models/model_H_2048L_8_VAE_alldata_0529_shuffle.pt
```

### 4. Sort saved embeddings

```bash
python -m deepspike sort --config configs/base.yaml --embeddings runs/example_encode/embeddings.npz --output runs/example_sort --cluster-method gmm --automated bic
```

### 5. Compare against manual labels

```bash
python -m deepspike compare --config configs/base.yaml --pred-csv runs/example_sort/pred.csv --output runs/example_compare
```

### 6. Train foundation model

```bash
python -m deepspike train-foundation --config configs/base.yaml --output runs/foundation_train --data "PATH_TO_FOUNDATION_PT"
```

Equivalent helper scripts:

```bash
python scripts/run_deepspike_pipeline.py --config configs/base.yaml --output runs/example_run --data "PATH_TO_RECORDING"
python scripts/train_foundation_model.py --config configs/base.yaml --output runs/foundation_train --data "PATH_TO_FOUNDATION_PT"
```

## Standard Outputs

Typical run artifacts are written under `runs/<name>/`:

- `config.json`
- `preprocessed.pt`
- `embeddings.npz`
- `pred.csv`
- `predictions.npz`
- `summary.json`
- `comparison/performance.csv` when comparison is enabled

## Data 

* Preprocessed data used for training the foundation model is available for download at [here](https://sid.erda.dk/cgi-sid/ls.py?share_id=FXbopEQZlB)


## Citation
Kindly use the following BibTeX entry if you use the code or data for your work.
```
@article{qiu2026deep-spike,
    title={DeepSpike: Foundation Model-based  Pipeline for Large-Scale Spike Sorting of Neural Activity},
    author={Renxiang Qiu and Michael Andersen and Jens Schouenborg and Raghavendra Selvan and Ole Kiehn}
    journal={Arxiv},
    year={2026}}
```
