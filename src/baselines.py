"""Recurrent models trained by the two Colab notebooks."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

BASELINES = ("LSTM", "GRU")


class RecurrentModel(nn.Module):
    def __init__(self, name: str, inputs: int, outputs: int) -> None:
        super().__init__()
        layer = {"LSTM": nn.LSTM, "GRU": nn.GRU}[name]
        self.rnn = layer(inputs, 64, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, outputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.rnn(inputs)
        return 1.5 * torch.sigmoid(self.head(hidden[:, -1]))


def load_baseline(path: Path, prep: dict[str, Any]) -> RecurrentModel:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["name"] != path.stem:
        raise ValueError("Tên mô hình không khớp với tệp trọng số.")
    for key in ("feature_columns", "target_columns", "horizons", "sequence_length"):
        if saved[key] != prep[key]:
            raise ValueError(f"{key} không khớp bộ tiền xử lý PI-BHTF.")
    if saved["horizons"] != list(range(1, 25)) or saved["sequence_length"] != 24:
        raise ValueError("Mô hình cần chuỗi 24 giờ và đủ H1–H24.")
    model = RecurrentModel(path.stem, len(saved["feature_columns"]), 48)
    model.load_state_dict(saved["state_dict"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Trọng số không hữu hạn.")
    return model.eval()


@torch.inference_mode()
def predict_baseline(model: RecurrentModel, sequence: np.ndarray) -> np.ndarray:
    values = model(torch.from_numpy(sequence)).numpy()
    if values.shape != (1, 48) or not np.isfinite(values).all():
        raise ValueError("Cần 48 giá trị dự báo hữu hạn.")
    return values.reshape(2, 24)
