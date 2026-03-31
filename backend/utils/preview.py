"""
Alaiyathi — True-colour preview generator
Converts a multi-band GeoTIFF to a base64-encoded JPEG for the frontend.
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio


def generate_true_color_preview(tif_path: str, max_dim: int = 800) -> str:
    """
    Generate a true-colour JPEG preview of a GeoTIFF file.

    For Landsat 8/9  : reads bands 4 (Red), 3 (Green), 2 (Blue)
    For Sentinel-2   : reads bands 3 (Red), 2 (Green), 1 (Blue) when 12-band
    For 3-band files : reads bands 1, 2, 3 directly
    For 7-band files : reads bands 3 (R), 2 (G), 1 (B) — common Landsat stack order

    Returns base64-encoded JPEG string.
    """
    with rasterio.open(tif_path) as src:
        count = src.count

        # Choose RGB band indices (1-based rasterio convention)
        if count >= 7:
            r_idx, g_idx, b_idx = 3, 2, 1   # Match inference.py order
        elif count >= 3:
            r_idx, g_idx, b_idx = 1, 2, 3
        else:
            # Greyscale fallback
            data = src.read(1).astype(np.float32)
            p2, p98 = np.percentile(data[data > 0], [2, 98]) if data.any() else (0, 1)
            data = np.clip((data - p2) / (p98 - p2 + 1e-8), 0, 1)
            return _array_to_b64_jpeg(np.stack([data, data, data], axis=-1), max_dim)

        bands = src.read([r_idx, g_idx, b_idx]).astype(np.float32)

    # 2 %–98 % stretch across ALL RGB bands to preserve true color balance
    valid_mask = bands > 0
    if not valid_mask.any():
        rgb = np.zeros((*bands.shape[1:], 3), dtype=np.float32)
        return _array_to_b64_jpeg(rgb, max_dim)
        
    valid_pixels = bands[valid_mask]
    p2, p98 = np.percentile(valid_pixels, [2, 98])
    denom = (p98 - p2 + 1e-8)
    
    # Apply global stretch, reshape back from (3, H, W) -> (H, W, 3)
    rgb = np.clip((bands - p2) / denom, 0, 1)
    rgb = np.transpose(rgb, (1, 2, 0))
    return _array_to_b64_jpeg(rgb, max_dim)


def _array_to_b64_jpeg(rgb: np.ndarray, max_dim: int = 800) -> str:
    """Resize to max_dim (longest edge) and encode as base64 JPEG."""
    h, w = rgb.shape[:2]
    scale = min(max_dim / h, max_dim / w, 1.0)
    new_h, new_w = int(h * scale), int(w * scale)

    # Simple nearest-neighbour resize using numpy slicing
    if scale < 1.0:
        row_idx = (np.linspace(0, h - 1, new_h)).astype(int)
        col_idx = (np.linspace(0, w - 1, new_w)).astype(int)
        rgb = rgb[row_idx][:, col_idx]

    fig, ax = plt.subplots(figsize=(new_w / 100, new_h / 100), dpi=100)
    ax.imshow(rgb, interpolation="bilinear")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)

    buf.seek(0)
    return base64.b64encode(buf.read()).decode()
