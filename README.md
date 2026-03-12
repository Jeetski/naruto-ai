# Naruto Hand Seals AI

Tools for collecting a Naruto hand-seal dataset, training a classifier, running webcam inference, and scraping jutsu hand-seal data.

## Repo Layout

- `src/capture/naruto_hand-seal_dataset_capture_tool.py`: webcam dataset capture tool
- `src/training/train_seal_model.py`: model training script with per-epoch checkpoints
- `src/inference/run_seal_detector.py`: live webcam inference
- `src/jutsu/scrape_jutsu.py`: jutsu data scraper
- `install_dependencies.ps1`: install Python dependencies into the local `venv`
- `git_sync.bat`: stage, commit, and push current changes

## Quick Start

```powershell
.\install_dependencies.ps1
python src\training\train_seal_model.py
```

More usage details are in [src/README.md](/C:/Users/david/naruto-ai/src/README.md).
