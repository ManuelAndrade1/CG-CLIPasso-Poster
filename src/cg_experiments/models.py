"""Frozen image-only CLIP; the ViT attention maps match local CLIPasso."""
from __future__ import annotations

import gc
from pathlib import Path
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from ._clip.model import ModifiedResNet, VisualTransformer
from .common import digest

MODELS = {
    "RN101": ("RN101.pt", "8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599"),
    "ViT-B/32": ("ViT-B-32.pt", "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
}
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def normalize(image):
    return (image - image.new_tensor(MEAN)[None, :, None, None]) / image.new_tensor(STD)[None, :, None, None]


def checkpoint(name, cache):
    filename, sha = MODELS[name]
    path = Path(cache) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if digest(path) != sha:
            raise RuntimeError(f"Checksum incorrecto: {path}. Conservar o retirar el archivo y volver a descargar.")
        return path
    url = f"https://openaipublic.azureedge.net/clip/models/{sha}/{filename}"
    print(f"Descargando {name} en {path}", flush=True)
    temp = path.with_suffix(".download")
    with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    if digest(temp) != sha:
        raise RuntimeError(f"Checksum incorrecto en descarga: {temp}")
    temp.replace(path)
    return path


def load_visual(name, cache, device):
    archive = torch.jit.load(str(checkpoint(name, cache)), map_location="cpu").eval()
    state = {k[len("visual."):]: v.float() for k, v in archive.state_dict().items() if k.startswith("visual.")}
    if name == "ViT-B/32":
        visual = VisualTransformer(224, 32, 768, 12, 12, 512)
    elif name == "RN101":
        visual = ModifiedResNet((3, 4, 23, 3), 512, 32, input_resolution=224, width=64)
    else:
        raise ValueError(name)
    visual.load_state_dict(state, strict=True)
    del archive, state
    gc.collect()
    return visual.float().eval().requires_grad_(False).to(device)


def saliency(image, cache, device):
    model = load_visual("ViT-B/32", cache, device)
    with torch.no_grad():
        model(normalize(image.to(device)))
        maps = [block.attn_probs.clamp(min=0).mean(dim=0)[0, 1:]
                for block in model.transformer.resblocks]
        relevance = torch.stack(maps).mean(dim=0).reshape(1, 1, 7, 7)
        relevance = F.interpolate(relevance, size=224, mode="bicubic", align_corners=False)
        array = relevance[0, 0].cpu().numpy().astype(np.float32)
    del model
    gc.collect()
    span = float(np.ptp(array))
    return (array - array.min()) / span if span > 1e-12 else np.ones_like(array)


class PerceptualLoss:
    """Original CLIPasso RN101 layer2+layer3 L2 and 0.1 cosine distance."""
    def __init__(self, target, cfg, cache, device):
        from torchvision import transforms
        self.device = device
        self.cfg = cfg
        self.model = load_visual("RN101", cache, device)
        self.target_cpu = target
        self.augment = transforms.Compose([
            transforms.RandomPerspective(fill=0, p=1.0, distortion_scale=0.5),
            transforms.RandomResizedCrop(224, scale=(0.8, 0.8), ratio=(1.0, 1.0)),
        ])
        with torch.no_grad():
            self.target_eval = self.features(normalize(target.to(device)))

    def features(self, x):
        m = self.model
        for conv, bn in [(m.conv1, m.bn1), (m.conv2, m.bn2), (m.conv3, m.bn3)]:
            x = m.relu(bn(conv(x)))
        x = m.avgpool(x)
        maps = [x]
        for layer in [m.layer1, m.layer2, m.layer3, m.layer4]:
            x = layer(x)
            maps.append(x)
        return m.attnpool(x), maps

    def __call__(self, sketch_cpu, training):
        sketches = [normalize(sketch_cpu)]
        targets = [normalize(self.target_cpu)]
        if training:
            for _ in range(self.cfg["augmentations"]):
                pair = self.augment(torch.cat([sketch_cpu, self.target_cpu]))
                sketches.append(normalize(pair[:1]))
                targets.append(normalize(pair[1:]))
        xs = torch.cat(sketches).to(self.device)
        if training and self.cfg["augmentations"]:
            with torch.no_grad():
                yf, ym = self.features(torch.cat(targets).to(self.device))
        else:
            yf, ym = self.target_eval
        xf, xm = self.features(xs)
        losses = {f"layer{i}": (a - b).square().mean() * weight
                  for i, (a, b, weight) in enumerate(zip(xm, ym, self.cfg["clip_layer_weights"])) if weight}
        losses["fc"] = (1 - F.cosine_similarity(xf, yf, dim=1)).mean() * self.cfg["clip_fc_weight"]
        return sum(losses.values()), losses
