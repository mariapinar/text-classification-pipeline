# Text Classification Pipeline 

## Overview
This repository contains an end-to-end, reproducible text classification
pipeline built using a pretrained Transformer model from the Hugging Face
ecosystem.

The pipeline includes:
- deterministic data loading and preprocessing
- fine-tuning and evaluation using Hugging Face Trainer
- experiment tracking and artifact management with MLflow
- standalone inference on new, unseen inputs
- optional Docker support for portable execution

A pipeline diagram is available at: docs/text-classification-pipeline-diagram.png

## Project structure
├── artifacts/          # Runtime outputs (not tracked by git)
├── configs/
│ └── default.yaml
├── data/               # Input data repository
├── docs/
│ ├── REPORT.md         # Short report
│ ├── text-classification-pipeline-diagram.png   # Pipeline diagram
├── mlruns/             # MLflow runs (not tracked by git)
├── src/
│ ├── config.py         # Config loading, overrides, validation
│ ├── data.py           # Dataset loading and splitting
│ ├── preprocessing.py  # Deterministic text preprocessing
│ ├── modeling.py       # Tokenizer 
│ ├── training.py       # Trainer setup 
│ ├── evaluation.py     # Metrics and evaluation
│ └── mlflow_utils.py   # MLflow helpers
├── train_pipeline.py   # Training entrypoint 
├── .gitignore          # Files and directories excluded from version control 
├── .dockerignore       # Files excluded from Docker build context
├── inference.py        # Inference entrypoint
├── requirements.txt
├── Dockerfile          # Optional containerization
└── README.md

## Python version
Python 3.11 is recommended (>=3.11,<3.12).

## Setup (Local)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training
### Run training locally
Run the full training pipeline using default configuration:
```bash
python -m train_pipeline --config configs/default.yaml
```
Common overrides:
```bash
python train_pipeline.py --data_path data/dataset.xlsx
python train_pipeline.py --override train.batch_size=32
```
During training, the pipeline will:
    - validate and resolve configuration
    - split the dataset deterministically (fixed seed)
    - apply deterministic preprocessing
    - fine-tune the pretrained model
    - evaluate on test split
    - save the best model
    - generate evaluation artifacts
    - (optionally) log everything to MLflow

All outputs are written to: artifacts/<RUN_ID>/

## Inference
The inference script loads a previously trained model and runs predictions
on new input texts. It is fully decoupled from training and can be run independently.

### Recomended: inference via --run_dir
This guarantees that the same configuration and preprocessing used during training are applied.
```bash
python inference.py --run_dir artifacts/<RUN_ID> --text "Example input text"
```
### Alternative: inference via --model_dir
```bash
python inference.py --model_dir artifacts/<RUN_ID>/model --config artifacts/<RUN_ID>/config_resolved.yaml --text "Example input text"
```
During inference, the pipeline will:
    - reuse the same preprocessing logic
    - support batch inputs and JSON files
    - return predicted label and probabilities

## Dataset

When selecting huggingface as source, the model is trained on the GermEval 2017 dataset (uhhlt/GermEval2017), loaded directly from the Hugging Face Datasets library. The dataset consists of annotated German tweets for offensive language detection and is used here for supervised text classification. Loading from Hugging Face ensures reproducibility and consistent preprocessing across environments.

## Docker 
Docker is provided as a convenience for containerized execution and portability.
### Build image
docker build -t text-classifier-ml .
### Run training (Linux / macOS)
```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  text-classifier-ml \
  python -m train_pipeline --config configs/default.yaml
```
### Run training (Windows PowerShell)
```bash
docker run --rm `
  -v "${PWD}\data:/app/data" `
  -v "${PWD}\artifacts:/app/artifacts" `
  -v "${PWD}\mlruns:/app/mlruns" `
  text-classifier-ml `
  python -m train_pipeline --config configs/default.yaml
```
### Run inference with Docker (Linux / macOS)
```bash
docker run --rm \
  -v "$(pwd)/artifacts:/app/artifacts" \
  text-classifier-ml \
  python -m inference --run_dir artifacts/<RUN_ID> --text "Example input text"
```
### Run inference with Docker (Windows PowerShell)
```bash
docker run --rm `
  -v "${PWD}\artifacts:/app/artifacts" `
  text-classifier-ml `
  python -m inference --run_dir artifacts/<RUN_ID> --text "Example input text"
```

## Configuration
All behavior is controlled via a single YAML file: configs/default.yaml .

The configuration defines:
    - dataset paths and schema
    - preprocessing behavior
    - model and tokenization parameters
    - training hyperparameters
    - MLflow tracking settings

Configurations are:
    - validated at runtime
    - resolved and saved per run
    - logged to MLflow for reproducibility
    
For each run, the fully resolved configuration is saved as: artifacts/<RUN_ID>/config_resolved.yaml
This file is the source of truth for reproducibility and is reused during inference.

More information about the parameters on:  configs/default.yaml

## Data handling
Input data is loaded from an Excel file (.xlsx) or from huggingface.
Required columns:
    - text: input text for classification
    - label: target class
Optional columns:
    - id

During training:
    - the dataset schema is validated
    - invalid or empty rows are removed
    - train / validation / test splits are created reproducibly using a fixed seed
    - label mappings (label2id, id2label) are generated and saved
    - dataset metadata is stored as artifacts

## Preprocessing
- Text preprocessing is intentionally minimal and deterministic:
    - control characters are removed
    - whitespace is normalized
- The same preprocessing logic is reused unchanged during inference.

## Model training
- Base model: distilbert/distilbert-base-german-cased
- Training is implemented using Hugging Face Trainer
- Dynamic padding is used for efficiency on CPU

## Evaluation metrics:
The evaluation metrics used are:
    - accuracy
    - macro F1
The best model is selected based on: train.metric_for_best_model (default: "macro_f1")
The final model and tokenizer are saved under: artifacts/<run_id>/model/

## Evaluation Artifacts
After training, evaluation artifacts are generated from the test split:
    - Confusion matrix (HTML, Plotly-based)
    - Classification report (JSON)
These are saved under: artifacts/<run_id>/eval/
Artifacts are also logged to MLflow.

## MLflow
MLflow is used for experiment tracking:
    - configuration parameters
    - training / validation / test metrics
    - model artifacts
    - evaluation artifacts
Launch MLflow UI:
```bash
mlflow ui
```
Then open: http://127.0.0.1:5000

## Artifacts and reproducibility
All runtime artifacts (models, checkpoints, configs, metrics) are created
automatically under the artifacts/ and mlruns/ directories.
This allows runs to be audited and reproduced reliably.

These directories are not tracked by git.

Each run stores:
    - the resolved configuration
    - dataset metadata
    - label mappings
    - the trained model and tokenizer
    - evaluation artifacts

## Reference run
A reference run is provided under: artifacts/example_default_run/
To reproduce it, run training with the same config and seed.
Expected test macro-F1: ≈ 0.537 (see classification_report.json).

To compare a new run:
```bash
python -c "import json; 
a=json.load(open('artifacts/example_default_run/eval/classification_report.json')); 
b=json.load(open('artifacts/<NEW_RUN>/eval/classification_report.json')); 
print('ref macro_f1=',a['macro avg']['f1-score']); 
print('new macro_f1=',b['macro avg']['f1-score'])"
```

### Troubleshooting
- If CUDA is unavailable, training falls back to CPU.
- If Plotly is missing, confusion matrix visualization is skipped.

## Runtime note
The first training run may take longer because the pretrained Hugging Face
model and tokenizer are downloaded and cached locally. Subsequent runs reuse
the cache and are significantly faster.

## Design notes
- Evaluation artifacts are best-effort and do not fail training.
- Metrics are computed via a Trainer-compatible interface.
- Logging and error handling are centralized in the pipeline entry points.
- Advanced optimization knobs are intentionally left at defaults to keep scope focused.


