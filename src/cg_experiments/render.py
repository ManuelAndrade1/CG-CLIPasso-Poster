from __future__ import annotations

from pathlib import Path
import torch


class Drawing(torch.nn.Module):
    """Curve parameters stay on CPU. Moving rendered pixels to MPS keeps autograd."""
    def __init__(self, points, width_mode, cfg):
        super().__init__()
        self.cfg = cfg
        self.mode = width_mode
        self.points = torch.nn.Parameter(torch.as_tensor(points).float().clone())
        if width_mode != "fixed":
            raise ValueError("Los experimentos del póster usan grosor fijo")
        self.register_buffer("fixed_widths", torch.full((len(points),), cfg["initial_width"]))
    def widths(self):
        return self.fixed_widths
    def optimizer(self):
        return torch.optim.Adam([{"params": [self.points], "lr": self.cfg["points_lr"]}])

    def scene(self):
        import pydiffvg
        pydiffvg.set_use_gpu(False)
        pydiffvg.set_device(torch.device("cpu"))
        shapes, groups = [], []
        for i, (points, width) in enumerate(zip(self.points, self.widths())):
            shapes.append(pydiffvg.Path(num_control_points=torch.tensor([2], dtype=torch.int32),
                                       points=points.contiguous(), stroke_width=width.contiguous(), is_closed=False))
            groups.append(pydiffvg.ShapeGroup(shape_ids=torch.tensor([i]), fill_color=None,
                                              stroke_color=torch.tensor([0., 0., 0., 1.])))
        return shapes, groups

    def forward(self):
        import pydiffvg
        shapes, groups = self.scene()
        size = self.cfg["size"]
        args = pydiffvg.RenderFunction.serialize_scene(size, size, shapes, groups)
        rgba = pydiffvg.RenderFunction.apply(size, size, 2, 2, 0, None, *args)
        image = rgba[:, :, 3:4] * rgba[:, :, :3] + (1 - rgba[:, :, 3:4])
        return image.permute(2, 0, 1).unsqueeze(0)

    def save_svg(self, path):
        import pydiffvg
        shapes, groups = self.scene()
        pydiffvg.save_svg(str(Path(path)), self.cfg["size"], self.cfg["size"], shapes, groups)

    def geometry_metrics(self):
        with torch.no_grad():
            t = torch.linspace(0, 1, 64)[None, :, None]
            p = self.points
            samples = ((1 - t) ** 3 * p[:, 0:1] + 3 * (1 - t) ** 2 * t * p[:, 1:2]
                       + 3 * (1 - t) * t ** 2 * p[:, 2:3] + t ** 3 * p[:, 3:4])
            lengths = (samples[:, 1:] - samples[:, :-1]).norm(dim=2).sum(dim=1)
            widths = self.widths()
            return {"width_min": widths.min().item(), "width_max": widths.max().item(),
                    "width_mean": widths.mean().item(), "width_std": widths.std(unbiased=False).item(),
                    "arc_length": lengths.sum().item(), "length_times_width": (lengths * widths).sum().item()}
