# MedVision AI

CNN for synthetic image classification, Grad-CAM and group-wise evaluation.

**Status:** Educational engineering prototype with a synthetic interactive demo and a separate public-dataset benchmark. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

## Quick start

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Architecture and methods

Synthetic 32×32 grayscale Gaussian spot images → CNN → class scores → Grad-CAM heatmap. Held-out generator seed. Two artificial noise groups, not demographic categories. Output heatmap generated in outputs/gradcam.png. No real imaging or clinical conclusions.

## Validation

Automated checks in test_main.py; CI uses Python 3.11. Synthetic experiments are not evidence of clinical performance.

## Next steps

Validate on appropriately licensed real-world data or hardware, document failure modes and verify security and performance. Never commit patient data or secrets.


## Interactive dashboard — Explainable image classification lab

Train a CNN on generated grayscale images, inspect held-out results by artificial noise group, and visualize Grad-CAM for a selected sample.

```bash
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

Open the local URL printed by Streamlit (normally http://127.0.0.1:8501). Light/dark themes are available in Streamlit settings. No credentials or patient data are required. The dashboard uses the same computational functions as the CLI.

Run dashboard checks with `python -m unittest dashboard_checks -v`. CI runs both core and dashboard tests. No hosted deployment or clinical validation is claimed.

[![Tests](https://github.com/Devil-506/MedVision-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/MedVision-AI/actions/workflows/tests.yml)


## V3 — Reproducible engineering evidence

Evaluate the trained CNN on three disjoint synthetic generation seeds, reporting confusion matrices, Brier score, ten-bin expected calibration error and artificial noise-group accuracy gap. Grad-CAM dimensions and numerical range are recorded. This is not a medical imaging or demographic fairness study.

Run `python validation.py` after installing the core requirements. The Tests workflow also uploads the generated JSON and installed dependency versions as the **engineering-evidence** artifact. Results are computed, not hard-coded; artifacts expire after 30 days.

### Local dashboard container

```bash
docker build -f Dockerfile.dashboard -t medtech-dashboard .
docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard
```

Open http://127.0.0.1:8501. A manually triggered container smoke-test workflow is included. No public deployment is implied. See [security notes](SECURITY.md).


## V4 — Explainable vision workbench

Train CNN → select held-out sample → inspect activation maps

```mermaid
flowchart LR
    N0["Synthetic images"]
    N1["CNN training"]
    N2["Held-out predictions"]
    N3["Grad-CAM and calibration"]
    N0 --> N1 --> N2 --> N3
```

Project-specific accent, native light/dark mode, interactive engineering evidence and JSON export. The [Browser demonstration workflow](https://github.com/Devil-506/MedVision-AI/actions/workflows/browser.yml) generates real desktop and mobile screenshots by executing the main demo. Download the application-screenshots artifact from a successful run. Browser smoke checks are not a full usability audit.


## V5 — Public dataset benchmark: BreastMNIST (MedMNIST v2)

MedMNIST v2, Yang et al., Scientific Data 10, 41 (2023), https://doi.org/10.1038/s41597-022-01721-8; https://medmnist.com/v2; BreastMNIST CC BY 4.0, source dataset attribution is listed in the official MedMNIST metadata. Official train/validation/test partitions (546/78/156), class-weighted CNN, validation-only checkpoint selection, aggregate test metrics. This is a separate research benchmark, not a diagnostic service. No images or individual predictions are uploaded.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/MedVision-AI/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. No results are asserted until the workflow has actually completed. Raw datasets remain outside version control.
