# Naruto Hand Seals AI

This project contains tools to capture, train, and run inference on Naruto hand seals using MediaPipe and PyTorch. It also includes a scraper for gathering jutsu data from Narutopedia.

## Directory Structure

*   `capture/`: Contains the hand-seal dataset collection tool.
    *   `naruto_hand-seal_dataset_capture_tool.py`: Runs the webcam capture tool to build the dataset.
*   `training/`: Contains the PyTorch training scripts.
    *   `train_seal_model.py`: Trains a MobileNetV3-Small classifier on the collected dataset.
*   `inference/`: Contains the live webcam inference scripts.
    *   `run_seal_detector.py`: Runs live detection using the trained PyTorch model.
*   `jutsu/`: Contains web scraping tools.
    *   `scrape_jutsu.py`: Scrapes jutsu hand-seal sequences from the Naruto wiki.

## Setup & Usage

### 1. Virtual Environment setup

Activate the virtual environment from the root `naruto-ai` directory:

```powershell
.\venv\Scripts\activate
```

Install dependencies:
```powershell
.\install_dependencies.ps1
```

### 2. Workflow Order

1.  **Capture Dataset**: 
    ```powershell
    python src\capture\naruto_hand-seal_dataset_capture_tool.py
    ```
2.  **Train Model**: (Make sure your dataset structure matches what the training script expects!)
    ```powershell
    python src\training\train_seal_model.py
    ```
3.  **Run Detector**:
    ```powershell
    python src\inference\run_seal_detector.py
    ```
4.  *(Optional)* **Scrape Jutsu Data**:
    ```powershell
    python src\jutsu\scrape_jutsu.py
    ```

## Safe Laptop Workflow

This project is lightweight for scraping and inference, but training can still hit a laptop hard if you run it carelessly.

Recommended workflow:

1. Capture a small dataset first.
2. Run training in short sessions.
3. Let one epoch finish, then check GPU, RAM, and thermals.
4. Stop with `Ctrl+C` if needed and resume later.

Training behavior:

* `src\training\train_seal_model.py` uses `BATCH_SIZE = 4` by default.
* A checkpoint is saved after every epoch.
* Re-running the script resumes automatically from `models/checkpoints/latest_checkpoint.pt`.

Useful commands:

```powershell
python src\training\train_seal_model.py
```

```powershell
nvidia-smi
```

If the laptop starts swapping memory or getting too hot, stop training and continue later. The latest checkpoint will remain available.
