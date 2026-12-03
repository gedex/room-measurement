"""Depth Pro worker: one JSON request per stdin line, one JSON reply per stdout line.

Request:  {"id": "...", "input": "/path/photo.jpg", "outDir": "/path/out"}
Reply:    {"id": "...", "ok": true, "width": W, "height": H, "focalPx": f, ...}
Writes <outDir>/image.jpg (oriented, resized RGB) and <outDir>/depth.f32
(little-endian float32 metres, row-major, H x W).
"""

import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import depth_pro
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

# Depth Pro runs internally at 1536 px; larger inputs only cost memory and transfer.
MAX_SIDE = 1536
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "depth_pro.pt"

logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="[worker] %(message)s")
log = logging.getLogger("worker")
log.setLevel(logging.INFO)


def reply(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device: torch.device):
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(CHECKPOINT))
    model, transform = depth_pro.create_model_and_transforms(config=config, device=device)
    model.eval()
    return model, transform


def process(model, transform, request: dict) -> dict:
    started = time.perf_counter()
    rgb, _, exif_f_px = depth_pro.load_rgb(request["input"])

    height, width = rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(height, width))
    if scale < 1.0:
        width, height = round(width * scale), round(height * scale)
        rgb = np.array(Image.fromarray(rgb).resize((width, height), Image.LANCZOS))

    f_px = torch.tensor(float(exif_f_px) * scale) if exif_f_px else None

    with torch.no_grad():
        prediction = model.infer(transform(rgb), f_px=f_px)

    depth = prediction["depth"].detach().cpu().numpy().astype("<f4")
    focal_px = float(prediction["focallength_px"])

    out_dir = Path(request["outDir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / "image.jpg", quality=92)
    depth.tofile(out_dir / "depth.f32")

    return {
        "width": width,
        "height": height,
        "focalPx": focal_px,
        "focalSource": "exif" if f_px is not None else "estimated",
        "depthMin": float(depth.min()),
        "depthMax": float(depth.max()),
        "ms": round((time.perf_counter() - started) * 1000),
    }


def main() -> None:
    if not CHECKPOINT.exists():
        reply({"fatal": f"Checkpoint missing at {CHECKPOINT}. Run: bun run setup"})
        sys.exit(1)

    device = pick_device()
    log.info("loading model on %s", device)
    model, transform = load_model(device)
    reply({"ready": True, "device": str(device)})

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            reply({"id": request["id"], "ok": True, **process(model, transform, request)})
        except Exception as error:  # noqa: BLE001 - every failure must reach the client
            log.exception("request %s failed", request.get("id"))
            reply({"id": request.get("id"), "ok": False, "error": str(error)})


if __name__ == "__main__":
    main()
