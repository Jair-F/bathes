import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class Network(nn.Module):
    def __init__(
        self,
        num_inputs: int = 14,
        num_outputs: int = 8,
        hidden_sizes: tuple[int, ...] | list[int] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        hidden_tuple = tuple(hidden_sizes)
        self.config: dict[str, Any] = {
            "num_inputs": num_inputs,
            "num_outputs": num_outputs,
            "hidden_sizes": list(hidden_tuple),
        }

        layers: list[nn.Module] = []
        in_dim = num_inputs
        for h in hidden_tuple:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, num_outputs))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw: torch.Tensor = self.layers(x)
        return F.softplus(raw) # activation func

    def save_checkpoint(
        self,
        filepath: str,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int = 0,
        loss: float | None = None,
        norm_stats: dict[str, torch.Tensor] | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        checkpoint: dict[str, Any] = {
            "config": self.config,
            "state_dict": self.state_dict(),
            "epoch": epoch,
            "loss": loss,
            "norm_stats": norm_stats,
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        }
        torch.save(checkpoint, filepath)

    @classmethod
    def load_checkpoint(
        cls,
        filepath: str,
        optimizer: torch.optim.Optimizer | None = None,
        device: torch.device | None = None,
        for_training: bool = False,
    ) -> tuple["Network", dict[str, Any]]:
        if device is None:
            device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu",
            )

        checkpoint: dict[str, Any] = torch.load(
            filepath,
            map_location=device,
            weights_only=True,
        )
        model = cls(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])

        if for_training:
            model.train()
            if optimizer and checkpoint.get("optimizer_state_dict"):
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            model.eval()

        return model, checkpoint

    def export_onnx(self, filepath: str, opset_version: int = 17) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        was_training = self.training
        orig_device = next(self.parameters()).device

        try:
            self.eval()
            self.to("cpu")
            dummy_input = torch.randn(1, self.config["num_inputs"], device="cpu")
            torch.onnx.export(
                self,
                (dummy_input,),
                filepath,
                input_names=["input"],
                output_names=["dosing_scaled"],
                dynamic_axes={
                    "input": {0: "batch_size"},
                    "dosing_scaled": {0: "batch_size"},
                },
                opset_version=opset_version,
            )
        finally:
            self.to(orig_device)
            if was_training:
                self.train()
