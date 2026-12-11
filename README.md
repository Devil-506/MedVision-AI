# MedVision AI

CNN for synthetic image classification, Grad-CAM and group-wise evaluation.

**Status:** Educational engineering prototype using synthetic data only. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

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
