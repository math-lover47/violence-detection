# Violence Detection

## Overview

This repository contains a PyTorch-based violence detection project trained on
the Kaggle `real-life-violence-situations-dataset`. The project includes:

- a training notebook for model development and evaluation
- a final exported model in `.safetensors` format
- a Python inference script for testing on real videos
- project documentation describing results and design decisions

The main goal of the project is to classify short video clips into:

- `NonViolence`
- `Violence`

## Installation

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

The project was trained on:

- `mohamedmustafa/real-life-violence-situations-dataset`

Expected dataset structure:

```text
Real Life Violence Dataset/
  NonViolence/
  Violence/
```

In Kaggle, the dataset path is typically:

```text
/kaggle/input/real-life-violence-situations-dataset/Real Life Violence Dataset
```

## Training

Training was performed in Kaggle using the notebook:

- [Link to Kaggle notebook](https://www.kaggle.com/code/serikbayarsen/violence-detection-5c4167)

The notebook includes:

- data loading
- train/validation/test splitting
- model training
- evaluation metrics
- confusion matrix visualization
- `.safetensors` export

## Final Result

Final held-out test result:

- Accuracy: `0.9317`
- Precision: `0.9514`
- Recall: `0.9133`
- F1-score: `0.9320`

Test confusion matrix:

```text
[[136   7]
 [ 13 137]]
```

## Inference

The repository includes a local inference script that loads the trained
`.safetensors` checkpoint and processes a video frame by frame.

Example:

```bash
python predict.py \
  --checkpoint best_model.safetensors \
  --video-path input/video.mp4 \
  --output-path output/result.mp4 \
  --no-display
```

Behavior:

- `NonViolence` is drawn in green
- `Violence` is drawn in red

Useful arguments:

- `--checkpoint`: path to the `.safetensors` model
- `--video-path`: input video path
- `--output-path`: annotated output video path
- `--threshold`: violence decision threshold
- `--predict-every`: run prediction every N frames
- `--cpu`: force CPU inference
- `--no-display`: disable realtime OpenCV window

## External Video Testing

The trained model was additionally tested on five real videos outside the
dataset. These tests were used as qualitative inference checks. The observed
behavior was generally good, although some false positive violence predictions
were observed on external material.

## Notes

- The final model artifact for submission is `best_model.safetensors`.
- Some notebook video previews may require conversion with `ffmpeg` for browser
  playback compatibility.
- For the methodological justification of architectural and training decisions,
  see [DECISION.md](/home/arsen/group_reid/violence-detection/DECISION.md).
