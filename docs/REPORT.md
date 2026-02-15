# Text Classification Pipeline – Design Report
## 1. Overview

This project implements a reproducible, modular, and extendable end-to-end text classification pipeline using a pretrained Transformer model from Hugging Face. The focus is on pipeline design, code clarity, and reproducibility, not on maximizing model performance.

The solution consists of two independent entrypoints:
    - train_pipeline.py – trains, evaluates, and logs a model run
    - inference.py – loads a trained model and produces predictions on new inputs

All experiments produce self-contained run artifacts that enable exact reproduction and reliable inference.

## 2. Pipeline Diagram

The following diagram illustrates the end-to-end training and inference
pipeline, highlighting data flow, reproducibility points, and persisted
artifacts.

![Text Classification Pipeline](test-classification-pipeline_diagram.png)

## 3. Artifacts and Their Purpose

Each training run produces a self-contained folder under artifacts/<RUN_DIR>/.

Core artifacts:
    - config_resolved.yaml: Final resolved configuration after applying CLI overrides. This is the single source of truth for reproducibility and is reused during inference to guarantee identical preprocessing and tokenization.

    - model/: Hugging Face–compatible serving bundle used for inference: model weights (model.safetensors), tokenizer files and config.json (includes label mapping).

Reproducibility and audit artifacts:
    - data_artifacts/
        - label2id.json / id2label.json: explicit label mapping used during training
        - data_metadata.json: dataset statistics and provenance
    - eval/: Transparent evaluation outputs for inspection and debugging.
        - classification_report.json
        - confusion_matrix.html
    - checkpoints/: Full Trainer checkpoints (optimizer, scheduler, RNG state). Useful for resuming or debugging training, not required for inference.
    - mlflow_run_id.txt (if MLflow enabled): Links local filesystem artifacts to the corresponding MLflow run.

## 4. Key Design Decisions

### Why MLflow?

MLflow provides a lightweight and widely adopted mechanism to track:
    - hyperparameters
    - metrics
    - artifacts (config, model, evaluation outputs)
This avoids custom logging code and makes experiment comparison straightforward.

### Why save config_resolved.yaml?

Reproducibility depends on the effective configuration, not just the base YAML file.
Saving the resolved config ensures:

    - all CLI overrides are captured
    - preprocessing and training settings can be exactly reused during inference
    - future readers can audit how a model was produced

### Why deterministic preprocessing?

Preprocessing is implemented as a deterministic, standalone module shared by training and inference.
This guarantees that:

    - the model sees identical input transformations in both phases
    - preprocessing behavior is explicit, configurable, and testable

### Why --run_dir as the primary inference interface?

Passing --run_dir allows inference to load:
    - the trained model
    - the exact configuration used during training

This is the safest and most reproducible way to run inference.
--model_dir is still supported for portability, with a warning when configuration is omitted.

## 5. Scope and Extensions

The pipeline is intentionally scoped for clarity:
    - Only high-impact training parameters are exposed via configuration
    - Advanced optimization knobs (e.g., LR schedulers, gradient accumulation) are left at Hugging Face defaults

The modular structure makes it straightforward to extend:
    - new preprocessing features
    - alternative Transformer models
    - additional evaluation metrics
    - deployment via Docker

