import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trainable(model, directory):
    """Load trainable deltas from any of this project's checkpoint formats (weights only)."""
    directory = Path(directory)
    manifest = directory / "manifest.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text()).get("files", {})
        if "checkpoint.pt" in files and sha256(directory / "checkpoint.pt") != files["checkpoint.pt"]:
            raise ValueError("checkpoint.pt does not match its manifest")
    payload = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    if float(payload.get("log_temperature", 0) or 0) != 0:
        raise ValueError("Checkpoint carries a non-unit temperature; not a trainable init")
    state, parameters = payload["trainable"], dict(model.named_parameters())
    expected = set(model.delta_parameter_names)
    if set(state) != expected:
        raise ValueError(f"Checkpoint/model parameter mismatch (wrong --model size or LoRA rank?): "
                         f"{len(expected - set(state))} missing, {len(set(state) - expected)} unexpected")
    with torch.no_grad():
        for name, tensor in state.items():
            if tensor.shape != parameters[name].shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid checkpoint tensor {name}: {tuple(tensor.shape)}")
            parameters[name].copy_(tensor.to(parameters[name]))
    return {"path": str(directory), "format": payload.get("format"), "progress": payload.get("progress"),
            "sha256": sha256(directory / "checkpoint.pt")}
