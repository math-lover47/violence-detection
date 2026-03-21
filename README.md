# violence-detection

PyTorch pipeline for violence / non-violence video classification on the Kaggle
`real-life-violence-situations-dataset` dataset.

The repository now includes:

- streaming video loading from disk instead of preloading the full dataset into RAM
- PyTorch training with a pretrained MobileNetV3 frame encoder and temporal LSTM
- validation / test evaluation scripts
- `.safetensors` export for the best model
- single-video prediction for the required 3-5 real internet videos

## Requirement Match

The PDF in [docs/Pytorch Model from dataset.pdf](/home/arsen/group_reid/violence-detection/docs/Pytorch%20Model%20from%20dataset.pdf) asks for:

- PyTorch model
- `85%+` accuracy target
- output in `.safetensors`
- validation on dataset videos
- validation on `3-5` real internet videos

This codebase is structured for that workflow.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Layout

Point training to the directory that contains these two folders:

```text
Real Life Violence Dataset/
  NonViolence/
  Violence/
```

On Kaggle that is typically:

```text
/kaggle/input/real-life-violence-situations-dataset/Real Life Violence Dataset
```

## Train

Example Kaggle command:

```bash
python train.py \
  --dataset-dir "/kaggle/input/real-life-violence-situations-dataset/Real Life Violence Dataset" \
  --output-dir artifacts/run1 \
  --epochs 12 \
  --head-epochs 3 \
  --batch-size 4 \
  --sequence-length 12 \
  --image-size 160 \
  --num-workers 2 \
  --mixed-precision
```

Notes:

- The backbone is frozen first, then unfrozen after `--head-epochs`.
- Frames are sampled on demand from video files, so RAM usage stays controlled.
- A metadata cache is stored in the dataset folder as `.video_metadata_cache.json`.
- Best validation weights are saved automatically.

## Outputs

Training writes these files under `--output-dir`:

- `best_model.pt`
- `best_model.safetensors`
- `best_metrics.json`
- `train_summary.json`
- `splits.json`

`best_model.safetensors` is the main artifact for the PDF requirement.

## Evaluate

Evaluate the saved model on the held-out validation or test split:

```bash
python evaluate.py \
  --checkpoint artifacts/run1/best_model.pt \
  --splits artifacts/run1/splits.json \
  --split test
```

## Predict On Real Videos

Run prediction on downloaded internet videos:

```bash
python predict.py \
  --checkpoint artifacts/run1/best_model.pt \
  --video-path path/to/video.mp4
```

Use this command on `3-5` real videos and include the results in your report or README.

## Practical Tuning

If training is too slow:

- reduce `--sequence-length` from `12` to `8`
- reduce `--image-size` from `160` to `128`
- keep `--batch-size 4` or lower it to `2`

If accuracy is below target:

- increase `--epochs`
- increase `--head-epochs` slightly
- keep `sequence-length >= 12` if runtime allows
- test `image-size 192`
- verify class balance and inspect misclassified videos from the test split

## Main Files

- [train.py](/home/arsen/group_reid/violence-detection/train.py)
- [evaluate.py](/home/arsen/group_reid/violence-detection/evaluate.py)
- [predict.py](/home/arsen/group_reid/violence-detection/predict.py)
- [src/violence_detection/data.py](/home/arsen/group_reid/violence-detection/src/violence_detection/data.py)
- [src/violence_detection/model.py](/home/arsen/group_reid/violence-detection/src/violence_detection/model.py)
