import json
import time
import numpy as np
import torch
from .common import fingerprint, load_torch, save_png, save_torch, sync, write_json
from .render import Drawing
VARIANTS = {
    "baseline": ("walk", "fixed"),
    "init_xdog_trace": ("xdog_trace", "fixed"),
    "init_text_direct_walk": ("init_text_direct_walk", "fixed"),
}
def evaluate(drawing, objective, step, seconds, init_seconds, device):
    sync(device)
    with torch.no_grad():
        image = drawing()
        total, components = objective(image, training=False)
        sync(device)
        value = float(total.item())
        if not np.isfinite(value):
            raise RuntimeError("Loss de evaluación no finita")
        metrics = {"step": step, "optimization_seconds": seconds,
                   "seconds_with_initialization": seconds + init_seconds,
                   "loss": value, "ink_fraction": float((1 - image.mean()).item()),
                   **drawing.geometry_metrics(), **{k: float(v.item()) for k, v in components.items()}}
    return metrics, image

def run_variant(directory, variant, data, receipt, cfg, seed, objective, device, signature, resume):
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        if not resume:
            raise RuntimeError(f"Resultado existente: {directory}; usar --resume o una salida nueva")
        result = json.loads(result_path.read_text())
        if result["signature"] != signature or result["steps_completed"] != cfg["steps"]:
            raise RuntimeError(f"Resultado incompatible: {directory}")
        print(f"SKIP {directory.name}", flush=True)
        return
    mode, widths = VARIANTS[variant]
    drawing = Drawing(data[mode], widths, cfg)
    optimizer = drawing.optimizer()
    torch.manual_seed(seed + 700001)  # Same augmentation sequence for all paired variants.
    start_step, elapsed, rows, best_loss = 0, 0.0, [], float("inf")
    checkpoint_path = directory / "checkpoint.pt"
    if checkpoint_path.exists():
        if not resume:
            raise RuntimeError(f"Checkpoint existente: {directory}; usar --resume")
        state = load_torch(checkpoint_path)
        if state["signature"] != signature or state["variant"] != variant:
            raise RuntimeError("Checkpoint incompatible")
        drawing.load_state_dict(state["drawing"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start_step, elapsed, rows, best_loss = state["step"], state["elapsed"], state["rows"], state["best_loss"]
    else:
        drawing.save_svg(directory / "initial.svg")
        metrics, image = evaluate(drawing, objective, 0, 0, receipt["initialization_seconds"][mode], device)
        rows.append(metrics)
        save_png(image, directory / "initial.png")
    anchor_hash = receipt.get("anchors_by_mode", {}).get(mode, receipt["anchors_sha256"])
    write_json(directory / "run.json", {"variant": variant, "initialization": mode, "width_mode": widths,
                                       "seed": seed, "signature": signature, "anchors_sha256": anchor_hash,
                                       "initial_points_sha256": fingerprint(data[mode].tolist())})
    print(f"RUN {directory.parent.name}/{variant}: {start_step}/{cfg['steps']}", flush=True)
    # Warm forward/backward kernels without taking an optimizer step or consuming
    # the paired augmentation stream. MPS compilation must not penalize baseline.
    rng_before_warmup = torch.get_rng_state()
    warm_loss, _ = objective(drawing(), training=True)
    warm_loss.backward()
    optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(rng_before_warmup)
    del warm_loss
    sync(device)
    clock_started = time.perf_counter()

    def save_state(step):
        sync(device)
        save_torch(checkpoint_path, {"signature": signature, "variant": variant, "step": step,
                                    "drawing": drawing.state_dict(), "optimizer": optimizer.state_dict(),
                                    "rng": torch.get_rng_state(), "elapsed": elapsed + time.perf_counter() - clock_started,
                                    "rows": rows, "best_loss": best_loss})

    step = start_step
    try:
        for step in range(start_step + 1, cfg["steps"] + 1):
            optimizer.zero_grad(set_to_none=True)
            image = drawing()
            loss, _ = objective(image, training=True)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Loss no finita en paso {step}")
            loss.backward()
            for parameter in drawing.parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(f"Gradiente ausente/no finito en paso {step}")
            optimizer.step()
            if step % cfg["eval_interval"] == 0 or step == cfg["steps"]:
                sync(device)
                seconds = elapsed + time.perf_counter() - clock_started
                metrics, image = evaluate(drawing, objective, step, seconds, receipt["initialization_seconds"][mode], device)
                rows.append(metrics)
                save_png(image, directory / f"step_{step:04d}.png")
                drawing.save_svg(directory / f"step_{step:04d}.svg")
                if metrics["loss"] < best_loss:
                    best_loss = metrics["loss"]
                    save_png(image, directory / "best.png")
                    drawing.save_svg(directory / "best.svg")
                print(f"  {step}/{cfg['steps']} loss={metrics['loss']:.6f} t={seconds:.1f}s width={metrics['width_mean']:.3f}", flush=True)
                write_json(directory / "metrics.json", rows)
            if step % cfg["checkpoint_interval"] == 0 or step == cfg["steps"]:
                save_state(step)
    except KeyboardInterrupt:
        # Only completed optimizer steps are safe to restore. The last periodic checkpoint is retained.
        print(f"Interrumpido; --resume recupera el último checkpoint de {directory}", flush=True)
        raise
    drawing.save_svg(directory / "final.svg")
    with torch.no_grad():
        save_png(drawing(), directory / "final.png")
    write_json(result_path, {"signature": signature, "variant": variant, "seed": seed,
                            "steps_completed": step, "best_loss": best_loss, "final": rows[-1],
                            "map_seconds": receipt["map_seconds"], "initialization_seconds": receipt["initialization_seconds"][mode],
                            "widths": drawing.widths().detach().tolist(),
                            "wall_seconds": elapsed + time.perf_counter() - clock_started})
