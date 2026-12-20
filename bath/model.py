import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout_p: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(width, width),
            nn.Dropout(dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.block(x)
        return out


class Network(nn.Module):
    """
    Chemistry-primary Tabular Residual Network with Bounded Time Modulation:
      - Bath chemistry backbone computes base dosing and maintenance logits.
      - Date/time modulator (with training-only group blackout) applies a strictly
        bounded tanh adjustment (+/- max_time_scale, default 8%) so timestamps
        refine predictions without ever doubling outputs.
    """

    def __init__(
        self,
        num_inputs: int = 19,
        num_outputs: int = 4,
        hidden_width: int = 96,
        num_blocks: int = 2,
        num_time_features: int = 6,
        num_binary_outputs: int = 2,
        time_blackout_p: float = 0.50,
        max_time_scale: float = 0.08,
        dropout_p: float = 0.15,
        use_hurdle_gate: bool = True,
    ) -> None:
        super().__init__()
        self.num_outputs = num_outputs
        self.num_time_features = num_time_features
        self.num_chem_features = num_inputs - num_time_features
        self.num_binary_outputs = num_binary_outputs
        self.num_cont_outputs = num_outputs - num_binary_outputs
        self.time_blackout_p = time_blackout_p
        self.max_time_scale = max_time_scale
        self.use_hurdle_gate = use_hurdle_gate

        self.config: dict[str, Any] = {
            "num_inputs": num_inputs,
            "num_outputs": num_outputs,
            "hidden_width": hidden_width,
            "num_blocks": num_blocks,
            "num_time_features": num_time_features,
            "num_binary_outputs": num_binary_outputs,
            "time_blackout_p": time_blackout_p,
            "max_time_scale": max_time_scale,
            "dropout_p": dropout_p,
            "use_hurdle_gate": use_hurdle_gate,
        }

        chem_raw_dim = num_outputs + (1 if use_hurdle_gate else 0)
        self.chem_proj = nn.Sequential(
            nn.Linear(self.num_chem_features, hidden_width),
            nn.SiLU(),
        )
        self.chem_blocks = nn.Sequential(
            *[_ResidualBlock(hidden_width, dropout_p) for _ in range(num_blocks)],
        )
        self.chem_head = nn.Sequential(
            nn.LayerNorm(hidden_width),
            nn.Linear(hidden_width, chem_raw_dim),
        )

        self.time_mod = nn.Sequential(
            nn.Linear(num_time_features + hidden_width, 32),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(32, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.num_time_features
        x_time = x[:, :t]
        x_chem = x[:, t:]

        h_chem: torch.Tensor = self.chem_blocks(self.chem_proj(x_chem))
        raw_chem: torch.Tensor = self.chem_head(h_chem)

        c = self.num_cont_outputs
        if self.use_hurdle_gate:
            gate_prob = torch.sigmoid(raw_chem[..., 0:1])
            cont_amt = F.softplus(raw_chem[..., 1 : 1 + c])
            base_cont = gate_prob * cont_amt
            base_bin_logits = raw_chem[..., 1 + c :]
        else:
            base_cont = F.softplus(raw_chem[..., :c])
            base_bin_logits = raw_chem[..., c:]

        if self.training and self.time_blackout_p > 0.0 and t > 0:
            keep_mask = (
                torch.rand(x.size(0), 1, device=x.device) >= self.time_blackout_p
            ).to(x.dtype)
        else:
            keep_mask = torch.ones((x.size(0), 1), device=x.device, dtype=x.dtype)

        time_in = torch.cat([x_time * keep_mask, h_chem.detach()], dim=-1)
        mod = torch.tanh(self.time_mod(time_in)) * keep_mask

        cont_out = base_cont * (1.0 + self.max_time_scale * mod[..., :c])
        bin_logits = base_bin_logits + (2.0 * self.max_time_scale) * mod[..., c:]
        bin_out = torch.sigmoid(bin_logits)
        return torch.cat([cont_out, bin_out], dim=-1)

    def save_checkpoint(
        self,
        filepath: str,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int = 0,
        loss: float | None = None,
        norm_stats: dict[str, torch.Tensor] | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        cpu_stats = (
            {k: v.detach().cpu() for k, v in norm_stats.items()}
            if norm_stats is not None
            else None
        )
        checkpoint: dict[str, Any] = {
            "config": self.config,
            "state_dict": cpu_state,
            "epoch": epoch,
            "loss": loss,
            "norm_stats": cpu_stats,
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