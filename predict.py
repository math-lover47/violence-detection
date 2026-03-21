import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


IMAGE_SIZE = 160
SEQUENCE_LENGTH = 12
HIDDEN_DIM = 256
DROPOUT = 0.3
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Model(nn.Module):
    def __init__(self, feature_dim: int = 576, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT) -> None:
        super().__init__()

        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, c, h, w = x.size()
        x = x.view(batch_size * seq_len, c, h, w)
        features = self.cnn(x)
        features = self.pool(features).flatten(1)
        features = features.view(batch_size, seq_len, -1)
        lstm_out, _ = self.lstm(features)
        lstm_out = lstm_out[:, -1, :]
        out = self.dropout(lstm_out)
        return self.fc(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run violence detection on a video with realtime overlay.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("best_model.safetensors"),
        help="Path to the .safetensors checkpoint.",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        required=True,
        help="Path to the input video.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Optional path to save the annotated video.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Violence threshold applied to sigmoid probability.",
    )
    parser.add_argument(
        "--predict-every",
        type=int,
        default=2,
        help="Run model every N frames once the sequence buffer is full.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable realtime window display and only save/process the video.",
    )
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = Model().to(device)
    state_dict = load_file(str(checkpoint_path))
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    frame_rgb = frame_rgb.astype(np.float32) / 255.0
    frame_rgb = (frame_rgb - MEAN) / STD
    frame_rgb = np.transpose(frame_rgb, (2, 0, 1))
    return torch.tensor(frame_rgb, dtype=torch.float32)


def build_overlay(label: str, probability: float) -> tuple[str, tuple[int, int, int]]:
    if label == "Violence":
        color = (0, 0, 255)
    else:
        color = (0, 180, 0)
    text = f"{label} {probability:.2%}"
    return text, color


@torch.no_grad()
def predict_video(
    model: nn.Module,
    video_path: Path,
    device: torch.device,
    threshold: float,
    predict_every: int,
    output_path: Path | None,
    show_window: bool,
) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    window_name = f"Violence Detection - {video_path.name}"
    frame_buffer: deque[torch.Tensor] = deque(maxlen=SEQUENCE_LENGTH)
    frame_index = 0
    current_probability = 0.0
    current_label = "NonViolence"
    display_enabled = show_window

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        frame_index += 1
        frame_buffer.append(preprocess_frame(frame))

        if len(frame_buffer) == SEQUENCE_LENGTH and frame_index % max(predict_every, 1) == 0:
            inputs = torch.stack(list(frame_buffer), dim=0).unsqueeze(0).to(device)
            logits = model(inputs)
            probability = torch.sigmoid(logits).item()
            current_probability = probability
            current_label = "Violence" if probability >= threshold else "NonViolence"

        text, color = build_overlay(current_label, current_probability)
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (10, 10), (width - 10, 70), color, 2)

        if writer is not None:
            writer.write(frame)

        if display_enabled:
            try:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            except cv2.error:
                display_enabled = False
                print("OpenCV GUI display is unavailable. Continuing without realtime window.")

    capture.release()
    if writer is not None:
        writer.release()
    if display_enabled:
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = parse_args()
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.checkpoint, device)

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Video: {args.video_path}")
    if args.output_path is not None:
        print(f"Saving annotated output to: {args.output_path}")
    if args.no_display:
        print("Realtime display disabled.")

    return predict_video(
        model=model,
        video_path=args.video_path,
        device=device,
        threshold=args.threshold,
        predict_every=args.predict_every,
        output_path=args.output_path,
        show_window=not args.no_display,
    )


if __name__ == "__main__":
    raise SystemExit(main())
