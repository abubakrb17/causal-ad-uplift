from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from causal_uplift.creative_schemas import PixelTelemetry, PlacementSpec

# (target_aspect_ratio, min_width, min_height)
PLACEMENT_SPECS: dict[PlacementSpec, tuple[float, int, int]] = {
    "square_1x1": (1.00, 600, 600),
    "meta_feed_4x5": (0.80, 600, 750),
    "meta_story_9x16": (0.5625, 600, 1066),
    "pmax_landscape_191x1": (1.91, 600, 314),
}


def match_placements(width: int, height: int, tolerance: float = 0.05) -> list[PlacementSpec]:
    ratio = width / height
    matched: list[PlacementSpec] = []
    for name, (target_ratio, min_w, min_h) in PLACEMENT_SPECS.items():
        if width >= min_w and height >= min_h and abs(ratio - target_ratio) <= tolerance:
            matched.append(name)
    return matched


def extract_pixel_telemetry(image_path: Path) -> PixelTelemetry:
    if not image_path.exists():
        raise FileNotFoundError(f"Creative image not found: {image_path}")

    file_size_kb = round(image_path.stat().st_size / 1024.0, 2)
    with Image.open(image_path) as img:
        width, height = img.size
        gray_img = img.convert("L")
        # Normalize longest edge to 512px so Laplacian sharpness is comparable across resolutions
        max_side = max(width, height)
        if max_side > 512:
            scale = 512.0 / max_side
            gray_img = gray_img.resize(
                (max(16, int(round(width * scale))), max(16, int(round(height * scale)))),
                Image.Resampling.BILINEAR,
            )
        arr = np.asarray(gray_img, dtype=np.float32)

    mean_brightness = float(arr.mean())
    rms_contrast = float(arr.std())

    # Discrete 2D Laplacian variance (blur / sharpness detector)
    lap = (
        -4.0 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )
    sharpness_laplacian = float(lap.var())

    # Gradient magnitude fraction (visual clutter / edge density proxy)
    gx = arr[1:-1, 2:] - arr[1:-1, :-2]
    gy = arr[2:, 1:-1] - arr[:-2, 1:-1]
    edge_density = float((np.hypot(gx, gy) > 40.0).mean())

    return PixelTelemetry(
        filename=image_path.name,
        width=width,
        height=height,
        aspect_ratio=round(width / height, 3),
        matched_placements=match_placements(width, height),
        mean_brightness=round(mean_brightness, 2),
        rms_contrast=round(rms_contrast, 2),
        sharpness_laplacian=round(sharpness_laplacian, 2),
        edge_density=round(edge_density, 4),
        file_size_kb=file_size_kb,
    )
