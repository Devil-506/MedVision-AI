# MedVision AI

CNN for synthetic image classification, Grad-CAM and group-wise evaluation.

[![Tests](https://github.com/Devil-506/MedVision-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/MedVision-AI/actions/workflows/tests.yml)

## Which image regions influence a simple classifier?

The CNN correctly classified all 120 generated images in each of three evaluation sets. The deliberately simple spot patterns make this a useful check of the pipeline but a poor estimate of performance on complex images. Inspect the Grad-CAM overlay alongside the input and compare it with the separate BreastMNIST experiment.

[Validation results](docs/validation.json) · [Experiment code](validation.py) · [Core implementation](main.py)

![Generated image, Grad-CAM map and activation overlay](docs/dashboard.png)

## Run the dashboard

From the repository root, use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit and select **Train and evaluate CNN**. The dashboard uses synthetic inputs and needs no credentials.

## How it works

```mermaid
flowchart LR
    N0["Synthetic images"]
    N1["CNN training"]
    N2["Held-out predictions"]
    N3["Grad-CAM and calibration"]
    N0 --> N1 --> N2 --> N3
```

Synthetic 32×32 grayscale Gaussian spot images → CNN → class scores → Grad-CAM heatmap. Held-out generator seed. Two artificial noise groups, not demographic categories. Output heatmap generated in outputs/gradcam.png. No real imaging or clinical conclusions.

## Compare your run with the published results

Open **Engineering evidence** to inspect the saved measurements. Select **Run extended validation** to calculate a fresh set under the same conditions. The table shows both runs and their signed differences. Select **Export measurements CSV** to save the comparison. Measurements may vary by machine and library version.

## Reproduce the validation

Evaluate the trained CNN on three disjoint synthetic generation seeds, reporting confusion matrices, Brier score, ten-bin expected calibration error and artificial noise-group accuracy gap. Grad-CAM dimensions and numerical range are recorded. This is not a medical imaging or demographic fairness study.

```bash
python -m unittest -v
python -m unittest dashboard_checks -v
python validation.py
```

The [saved report](docs/validation.json) comes from a local run with Python 3.12.14 on x86-64 Linux. Results can vary with hardware and library versions. The screenshot shows the interactive demo, which can use different settings from the validation script.

## Public dataset benchmark: BreastMNIST (MedMNIST v2)

MedMNIST v2, Yang et al., Scientific Data 10, 41 (2023), https://doi.org/10.1038/s41597-022-01721-8; https://medmnist.com/v2; BreastMNIST CC BY 4.0, source dataset attribution is listed in the official MedMNIST metadata. Official train/validation/test partitions (546/78/156), class-weighted CNN, validation-only checkpoint selection, aggregate test metrics. This is a separate research benchmark, not a diagnostic service. No images or individual predictions are uploaded.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/MedVision-AI/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. Raw datasets remain outside version control.

## Measured public benchmark (18 December 2026)

Balanced accuracy **60.34%**, ROC AUC **0.6433**, 156 held-out images. The model missed 16 of 42 malignant labels and classified 47 of 114 normal/benign labels as malignant. The synthetic benchmark does not predict performance on real images.

[Permanent aggregate report](docs/public-benchmark-2026-12-18.json) · [Successful CI execution](https://github.com/Devil-506/MedVision-AI/actions/runs/50263376705). This is a research benchmark, not clinical or embedded-device validation.

## Spatial CNN experiment (18 December 2026)

The exploratory variant uses convolutional blocks with batch normalization, coarse spatial pooling, dropout, weight decay and train-only augmentation. Checkpoint selection uses validation balanced accuracy. The same published test partition was examined previously, so this comparison is development evidence, not an independent final evaluation.

| Model | Balanced accuracy | ROC AUC | False positives | False negatives |
|---|---:|---:|---:|---:|
| Original CNN | 60.34% | 0.6433 | 47 | 16 |
| Spatial CNN | 81.14% | 0.8891 | 5 | 14 |

[Complete comparison](docs/spatial-comparison-2026-12-18.json) · [CI execution](https://github.com/Devil-506/MedVision-AI/actions/runs/50269930825)

Reproduce with `python public_benchmark.py --architecture spatial --epochs 30`. The synthetic Grad-CAM dashboard remains a separate experiment; the medical benchmark is not deployed for diagnosis.

## Scope and development

This educational prototype was developed with AI assistance. It has no clinical validation and should never guide patient care or safety-critical decisions. See the [security notes](SECURITY.md).

To run the dashboard in Docker, build with `docker build -f Dockerfile.dashboard -t medtech-dashboard .` and start with `docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard`. Open http://127.0.0.1:8501.
