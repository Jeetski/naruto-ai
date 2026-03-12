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
pip install opencv-python mediapipe numpy torch torchvision tqdm requests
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
