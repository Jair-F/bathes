import torch
import os


class Network(torch.nn.Module):
    def __init__(self, num_inputs: int, num_outputs: int, hidden_sizes=(30, 20)):
        # super().__init__()

        # self.layers = torch.nn.Sequential(
        #     torch.nn.Linear(num_inputs, 30),
        #     torch.nn.ReLU(),

        #     torch.nn.Linear(30, 20),
        #     torch.nn.ReLU(),

        #     # output layer
        #     torch.nn.Linear(20, num_outputs),
        # )

        super().__init__()
        # Store all architecture config in one clean dictionary
        self.config = {
            "num_inputs": num_inputs,
            "num_outputs": num_outputs,
            "hidden_sizes": list(hidden_sizes),
        }

        layers = []
        in_dim = num_inputs
        for h in hidden_sizes:
            layers.extend([torch.nn.Linear(in_dim, h), torch.nn.ReLU()])
            in_dim = h
        layers.append(torch.nn.Linear(in_dim, num_outputs))
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        logits = self.layers(x)
        return logits

    def save_checkpoint(self, filepath: str, optimizer=None, epoch: int = 0, loss: float = None):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        checkpoint = {
            "config": self.config,
            "state_dict": self.state_dict(),
            "epoch": epoch,
            "loss": loss,
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        }
        torch.save(checkpoint, filepath)

    @classmethod
    def load_checkpoint(cls, filepath: str, optimizer:torch.optim.Optimizer=None, device=None, for_training: bool = False):
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )

        checkpoint = torch.load(filepath, map_location=device, weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)

        if for_training:
            model.train()
            if optimizer and checkpoint["optimizer_state_dict"]:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            model.eval()

        return model, checkpoint

    def export_onnx(self, filepath: str):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        self.eval()
        # Move to CPU for clean, hardware-agnostic export
        cpu_model = self.to("cpu")
        dummy_input = torch.randn(1, self.config["num_inputs"])

        torch.onnx.export(
            cpu_model,
            dummy_input,
            filepath,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=17,
        )

