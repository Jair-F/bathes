#! python3

from pathlib import Path
from typing import Any

import torch
import uvicorn
from const import VERSION
from dataset import FEATURE_COLS
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from train import MODEL_PATH, device, predict_sample
from model import Network

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

app = FastAPI(title="Bathes", version=VERSION)
app.mount("/static", StaticFiles(directory=TEMPLATES_DIR), name="static")

_STATE: dict[str, Any] = {}


def _get_model_and_stats(
    model_path: Path = MODEL_PATH,
) -> tuple[Network, dict[str, torch.Tensor]]:
    if "model" not in _STATE:
        if not model_path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model checkpoint not found at {model_path}. "
                    "Run bath/main.py first."
                ),
            )
        model, checkpoint = Network.load_checkpoint(
            str(model_path),
            device=device,
            for_training=False,
        )
        _STATE["model"] = model
        _STATE["norm_stats"] = checkpoint["norm_stats"]
    model_cached: Network = _STATE["model"]
    norm_stats: dict[str, torch.Tensor] = _STATE["norm_stats"]
    return model_cached, norm_stats


@app.get("/")
@app.get("/213")
def bath_213_page() -> FileResponse:
    return FileResponse(TEMPLATES_DIR / "213.html")


@app.get("/215")
def bath_215_page() -> FileResponse:
    return FileResponse(TEMPLATES_DIR / "215.html")


@app.get("/version")
def get_version() -> dict[str, str]:
    return {"version": VERSION}


@app.post("/predict")
def predict(payload: dict[str, float]) -> dict[str, float]:
    missing = [col for col in FEATURE_COLS if col not in payload]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required input parameters: {', '.join(missing)}",
        )

    model, norm_stats = _get_model_and_stats()
    return predict_sample(model, norm_stats, payload)


# To add another neural network later:
# 1. Create bath/templates/<name>.html reusing /static/styles.css and /static/bar.html
# 2. Add a link in bath/templates/bar.html
# 3. Add a @app.get("/<name>") route and @app.post("/predict/<name>") endpoint here


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)