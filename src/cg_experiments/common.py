from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def save_torch(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def load_torch(path):
    # Our checkpoints contain tensors and plain containers only.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Local validation with the original PyTorch 1.13 environment.
        return torch.load(path, map_location="cpu")


def select_device(name):
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS no disponible. Usar Python arm64 y PyTorch con MPS en macOS; --device cpu es explícito.")
    elif name != "cpu":
        raise ValueError("Dispositivo admitido: mps o cpu")
    return torch.device(name)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def environment(device):
    import torchvision
    import scipy
    import skimage
    import PIL
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "skimage": skimage.__version__, "Pillow": PIL.__version__,
            "clip_device": str(device), "renderer_device": "cpu", "dtype": "float32",
            "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
            "torch_threads": torch.get_num_threads()}


def prepare_image(source, size=224):
    with Image.open(source) as original:
        rgba = ImageOps.exif_transpose(original).convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    scale = size / max(image.size)
    dimensions = tuple(max(1, min(size, round(v * scale))) for v in image.size)
    offset = tuple((size - v) // 2 for v in dimensions)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image.resize(dimensions, Image.Resampling.LANCZOS), offset)
    valid = np.zeros((size, size), dtype=bool)
    x, y = offset
    valid[y:y + dimensions[1], x:x + dimensions[0]] = True
    tensor = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
    return canvas, tensor, valid


def save_png(tensor, path):
    array = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    Image.fromarray(np.round(array * 255).astype(np.uint8)).save(path)
