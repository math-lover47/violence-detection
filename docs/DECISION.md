# Methodological Decisions

## Purpose

This document summarizes the main methodological decisions made in the project.
It is intended as a concise research-oriented explanation of what approach was
chosen, why it was chosen, and how the final system should be interpreted.

The emphasis here is not on line-by-line code explanation, but on the reasoning
behind the technical choices.

## 1. Problem Formulation

The task was formulated as binary video classification:

- `NonViolence`
- `Violence`

This formulation was chosen because it matches both the structure of the
dataset and the practical goal of the project. The objective was not to
distinguish many detailed activity classes, but to determine whether violent
behavior is present in a short video segment.

## 2. Chosen Architecture

The final model follows a CNN-LSTM design:

- a pretrained convolutional backbone for spatial feature extraction
- a recurrent temporal module for sequence modeling
- a lightweight classifier head for final binary decision making

More specifically, the final system uses:

- `MobileNetV3-Small` as the visual backbone
- a bidirectional `LSTM` as the temporal modeling block

### Why this architecture was chosen

Violence is a temporal phenomenon. In many cases, a single frame is not enough
to distinguish between normal interaction and aggressive behavior. Temporal
structure, body motion, and interaction dynamics across consecutive frames are
important. For this reason, a frame-only classifier was not considered
sufficient.

At the same time, full video architectures such as large 3D CNNs or
transformer-based video models were not selected because the project had to be
trained in Kaggle under practical memory and runtime limits. The chosen
CNN-LSTM design provided a better balance between:

- representational power
- training stability
- memory efficiency
- implementation simplicity

## 3. Why MobileNetV3-Small Was Selected

The pretrained backbone was chosen with two constraints in mind:

- the model had to be strong enough to reach the required accuracy
- the model had to fit safely within Kaggle GPU limitations

`MobileNetV3-Small` was chosen because it offers:

- better pretrained features than a very weak lightweight backbone
- lower memory demand than larger CNNs
- reasonable speed during training and inference

## 4. Why Temporal Modeling Was Retained

Temporal modeling was retained because violence detection depends not only on
what appears in a frame, but also on how people move and interact across time.
Examples such as pushing, striking, chasing, and escalation are inherently
dynamic. The LSTM was therefore used to aggregate information from a sequence of
sampled frames rather than classifying each frame independently.

## 5. Why the Input Was Reduced to 12 Frames of 160 x 160

The final configuration uses:

- `12` sampled frames per video
- input frame size `160 x 160`

This choice was mainly driven by the need to prevent out-of-memory failures
while preserving enough spatial and temporal information for the task. Larger
inputs were possible in principle, but they were less reliable in the Kaggle
environment. The selected configuration represented a compromise between model
capacity and execution safety.

## 6. Why Pretraining and Fine-Tuning Were Used

The project used a pretrained ImageNet backbone followed by task-specific
fine-tuning. This decision was motivated by three considerations:

- the violence dataset is not large enough to justify training the visual
  encoder from scratch
- pretrained features accelerate convergence
- transfer learning generally improves performance on small-to-medium datasets

A staged fine-tuning procedure was adopted:

1. first train the temporal/classification layers while the backbone is frozen
2. then unfreeze the backbone and continue fine-tuning with a smaller learning
   rate

This approach was chosen to stabilize optimization and protect useful pretrained
features during the early stage of training.

## 7. Why Stratified Splitting and Reproducibility Controls Were Used

The data were split into train, validation, and test sets using stratification.
This was done to preserve class balance across subsets and to reduce the chance
that evaluation results would be distorted by accidental imbalance.

In addition, fixed random seeds were used for reproducibility. This is
important in an academic setting because the reported result should not depend
entirely on one favorable random split.

## 8. Why Mixed Precision Was Used

Mixed precision training was enabled as a practical optimization. The main
reasons were:

- reduced GPU memory usage
- faster training
- ability to use a stronger configuration within the notebook constraints

This was not a conceptual modeling change, but an engineering decision to make
the selected model train reliably in Kaggle.

## 9. Why the Loss Was Formulated With Logits

The final model outputs raw logits and uses `BCEWithLogitsLoss`. This choice was
made because it is numerically stable and compatible with mixed precision. It is
also the standard binary classification formulation in modern PyTorch pipelines.

## 10. Why Early Stopping Was Used

Early stopping was used to terminate training when validation performance no
longer improved. This decision was made to:

- reduce the risk of overfitting
- avoid wasting Kaggle session time
- keep the final checkpoint aligned with the best validation result rather than
  the last epoch

## 11. Why `.safetensors` Was Chosen as the Final Format

- safe
- lightweight
- appropriate for storing weights separately from model code
- convenient for later inference scripts

## 12. Inference Design

The final inference pipeline processes videos with a sliding temporal window.
For each new segment of frames, the model predicts a violence probability and
renders an overlay onto the video:

- green for `NonViolence`
- red for `Violence`

### Why this inference design was chosen

The purpose of inference was not only to obtain a single label for an entire
video, but to demonstrate how the system behaves over time on realistic video
material. A sliding-window approach is better suited for this than one global
clip-level label because it more closely resembles operational use.

## 13. Why Five External Videos Were Selected

To test qualitative generalization, five external videos were used. For rapid
data collection and a clear violence signal, boxing and MMA videos from YouTube
were selected. This decision was pragmatic:

- such material is easy to locate quickly
- the actions are visually dynamic and clearly contact-based
- they provide a straightforward test of whether the model reacts to aggressive
  motion patterns

### Interpretation of this choice

These videos were suitable for quick qualitative screening, but they are not a
perfect match to the original surveillance-style dataset. Combat sports differ
from real-world assault in:

- camera viewpoint
- scene context
- athlete behavior
- motion regularity

For that reason, these inference tests should be interpreted as qualitative
generalization checks rather than formal benchmark evaluation.

## 14. Observed Weakness: False Positives

The main qualitative weakness observed during external inference was false
positive violence detection. In practical terms, the model sometimes predicted
violence in situations that were not intended to be classified as real
violence.

The most plausible reason is domain shift. The model was trained primarily on a
particular dataset distribution, while the external videos introduced:

- different cameras
- different framing and distance
- different motion patterns
- different social behavior than the training set

This suggests that the model has learned useful violence-sensitive patterns, but
also that some high-motion or high-contact scenes can trigger overly aggressive
predictions.

## 15. Final Interpretation of Results

The final held-out test result was:

- Accuracy: `0.9317`
- Precision: `0.9514`
- Recall: `0.9133`
- F1-score: `0.9320`

The results suggest that the chosen CNN-LSTM architecture is strong enough for
dataset-level violence classification, while still compact enough to train in a
practical notebook setting.

## 16. Main Takeaway

The central design decision of the project was to prioritize a balanced model:

- lightweight enough to train safely in Kaggle
- simple enough to explain clearly
- suitable for later inference on real videos

The final pipeline reflects that balance. It should be understood as a
practical research prototype rather than a fully domain-robust production
system.
