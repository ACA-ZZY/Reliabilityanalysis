from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .resunet import ResUNet


def build_model(in_channels: int = 2, out_channels: int = 3, device: str | torch.device = "cpu") -> ResUNet:
    return ResUNet(in_channels=in_channels, out_channels=out_channels).to(device)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu", trust_legacy_pickle: bool = False) -> Any:
    path = Path(path)
    if trust_legacy_pickle:
        return torch.load(path, map_location=device, weights_only=False)
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model_cfg = checkpoint.get("model", {})
        model = build_model(
            in_channels=int(model_cfg.get("in_channels", 2)),
            out_channels=int(model_cfg.get("out_channels", 3)),
            device=device,
        )
        model.load_state_dict(checkpoint["state_dict"])
        return model
    return checkpoint


def save_state_dict_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    in_channels: int = 2,
    out_channels: int = 3,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "model": {"class": "ResUNet", "in_channels": int(in_channels), "out_channels": int(out_channels)},
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
