from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from .models import CNNModel


def default_preprocess() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


class DigitPredictor:
    def __init__(self, weights_path: str | Path, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cpu")
        self.model = CNNModel().to(self.device)
        state = torch.load(str(weights_path), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.transform = default_preprocess()

    def predict_from_rgba_numpy(self, rgba: np.ndarray) -> int:
        image = Image.fromarray(rgba.astype("uint8")).convert("L")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor)
            pred = output.argmax(dim=1, keepdim=True)
        return int(pred.item())


__all__ = ["DigitPredictor", "default_preprocess"]


