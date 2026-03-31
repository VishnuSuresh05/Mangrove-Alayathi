"""
Alaiyathi — Mangrove Detection Inference Pipeline
Sliding window inference for large-scale mangrove detection from satellite imagery.
"""

import numpy as np
import rasterio
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

try:
    from tensorflow import keras
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class MangroveInference:
    """
    Sliding window inference for large-scale mangrove detection.
    Processes large satellite scenes by tiling into 256×256 patches,
    running the model on each, and stitching results back with Gaussian blending.
    """

    def __init__(self, model_path: str, window_size: int = 256, stride: int = 128, batch_size: int = 32):
        """
        Args:
            model_path:  Path to trained .keras model file.
            window_size: Patch size (must match training — default 256).
            stride:      Sliding step; overlap = window_size - stride.
            batch_size:  Patches to process per GPU/CPU batch.
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is not installed. Run: pip install tensorflow")

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        print(f"[Alaiyathi] Loading model from {model_path} …")
        self.model = keras.models.load_model(str(model_path))
        self.window_size = window_size
        self.stride = stride
        self.batch_size = batch_size
        self.target_bands = 7  # Must match training configuration

        print(f"[Alaiyathi] Model ready. Input shape: {self.model.input_shape}")

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _normalize_bands(self, bands: np.ndarray) -> np.ndarray:
        """Per-band 2–98 percentile stretch → [0, 1]."""
        normalized = np.zeros_like(bands, dtype=np.float32)
        for i in range(bands.shape[2]):
            band = bands[:, :, i]
            valid = band[band > 0]
            if len(valid) == 0:
                continue
            p2, p98 = np.percentile(valid, [2, 98])
            normalized[:, :, i] = np.clip((band - p2) / (p98 - p2 + 1e-8), 0, 1)
        return normalized

    def _compute_indices(self, img: np.ndarray) -> np.ndarray:
        """Append NDVI and NDWI channels to a 7-band normalised image → 9 bands."""
        red   = img[:, :, 2].astype(np.float32)
        nir   = img[:, :, 3].astype(np.float32)
        green = img[:, :, 1].astype(np.float32)

        ndvi = np.where((nir + red) > 0, (nir - red) / (nir + red + 1e-8), 0.0)
        ndwi = np.where((green + nir) > 0, (green - nir) / (green + nir + 1e-8), 0.0)

        # Scale to [0, 1]
        ndvi = ((ndvi + 1) / 2.0)[:, :, np.newaxis]
        ndwi = ((ndwi + 1) / 2.0)[:, :, np.newaxis]
        return np.concatenate([img, ndvi, ndwi], axis=2)

    def _extract_windows(self, image: np.ndarray):
        """
        Extract overlapping patches using a sliding window.

        Returns:
            windows  : list of (window_size, window_size, C) arrays
            positions: list of (row_offset, col_offset) tuples
        """
        h, w, _ = image.shape

        # Pad if image is smaller than the window
        if h < self.window_size or w < self.window_size:
            ph = max(0, self.window_size - h)
            pw = max(0, self.window_size - w)
            image = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            h, w = image.shape[:2]

        n_rows = max(1, ((h - self.window_size) // self.stride) + 1)
        n_cols = max(1, ((w - self.window_size) // self.stride) + 1)

        windows, positions = [], []
        for row in range(n_rows):
            for col in range(n_cols):
                r = min(row * self.stride, h - self.window_size)
                c = min(col * self.stride, w - self.window_size)
                windows.append(image[r : r + self.window_size, c : c + self.window_size, :])
                positions.append((r, c))

        return windows, positions

    def _create_gaussian_weights(self, size: int) -> np.ndarray:
        """2-D Gaussian kernel; peaks at centre, falls to ~0 at edges."""
        ax = np.linspace(-(size - 1) / 2.0, (size - 1) / 2.0, size)
        g1d = np.exp(-0.5 * np.square(ax) / np.square(size / 4))
        kernel = np.outer(g1d, g1d)
        return kernel / kernel.max()

    def _reconstruct_map(self, predictions, positions, image_shape) -> np.ndarray:
        """Stitch per-patch predictions into a full confidence map via Gaussian blending."""
        h, w = image_shape[:2]
        pred_sum = np.zeros((h, w), dtype=np.float32)
        wgt_sum  = np.zeros((h, w), dtype=np.float32)
        gw = self._create_gaussian_weights(self.window_size)

        for pred, (r, c) in zip(predictions, positions):
            er = min(r + self.window_size, h)
            ec = min(c + self.window_size, w)
            ah, aw = er - r, ec - c
            pred_sum[r:er, c:ec] += pred * gw[:ah, :aw]
            wgt_sum[r:er, c:ec]  += gw[:ah, :aw]

        return np.divide(pred_sum, wgt_sum, where=wgt_sum > 0,
                         out=np.zeros_like(pred_sum))

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def predict_scene(self, tif_path: str, output_dir: str = None,
                      confidence_threshold: float = 0.5) -> dict:
        """
        Run end-to-end inference on a GeoTIFF satellite scene.

        Args:
            tif_path:             Path to input .tif file.
            output_dir:           Optional folder to save GeoTIFF outputs + JPG.
            confidence_threshold: Binary classification cut-off (default 0.5).

        Returns:
            dict with keys: confidence_map, binary_mask, metrics, metadata.
        """
        tif_path = str(tif_path)
        print(f"\n[Alaiyathi] Processing: {tif_path}")

        # 1. Read raster ------------------------------------------------
        with rasterio.open(tif_path) as src:
            transform   = src.transform
            crs         = src.crs
            bounds      = src.bounds
            print(f"[Alaiyathi] Scene: {src.width}×{src.height} px, {src.count} bands")

            if src.count == self.target_bands:
                image = src.read().transpose(1, 2, 0)
            elif src.count == 3:
                rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
                image = np.zeros((*rgb.shape[:2], self.target_bands))
                image[:, :, :3] = rgb
                image[:, :, 3]  = (rgb[:, :, 0] + rgb[:, :, 1]) / 2  # pseudo-NIR
                image[:, :, 4]  = rgb[:, :, 1]
                image[:, :, 5]  = (rgb[:, :, 1] + rgb[:, :, 2]) / 2  # pseudo-SWIR
                image[:, :, 6]  = rgb[:, :, 0]
            else:
                n = min(src.count, self.target_bands)
                image = src.read(list(range(1, n + 1))).transpose(1, 2, 0)
                if n < self.target_bands:
                    pad = np.zeros((*image.shape[:2], self.target_bands - n))
                    image = np.concatenate([image, pad], axis=2)

            # Pixel area for metric calculation
            pixel_w = abs(transform[0])
            pixel_h = abs(transform[4])
            pixel_area_ha = (pixel_w * pixel_h) / 10_000

        original_shape = image.shape
        print(f"[Alaiyathi] Image shape: {original_shape}")

        # 2. Normalise ---------------------------------------------------
        print("[Alaiyathi] Normalising bands …")
        img_norm = self._normalize_bands(image)

        expected_bands = self.model.input_shape[-1]
        if expected_bands == 9 and img_norm.shape[-1] == 7:
            print("[Alaiyathi] Appending NDVI / NDWI indices …")
            img_norm = self._compute_indices(img_norm)

        # 3. Tile --------------------------------------------------------
        print("[Alaiyathi] Extracting sliding windows …")
        windows, positions = self._extract_windows(img_norm)
        print(f"[Alaiyathi] Total patches: {len(windows)}")

        # 4. Batch predict -----------------------------------------------
        print("[Alaiyathi] Running model inference …")
        predictions = []
        for i in tqdm(range(0, len(windows), self.batch_size), desc="Batches"):
            batch = np.array(windows[i : i + self.batch_size], dtype=np.float32)
            preds = self.model.predict(batch, verbose=0)
            predictions.extend(preds.flatten())

        predictions = np.array(predictions)

        # 5. Reconstruct -------------------------------------------------
        print("[Alaiyathi] Reconstructing prediction map …")
        raw_map = self._reconstruct_map(predictions, positions, original_shape)
        
        # Invert probability map assuming the model was trained with:
        # Class 0 = Mangrove, Class 1 = Non-Mangrove 
        confidence_map = 1.0 - raw_map
        
        binary_mask    = (confidence_map >= confidence_threshold).astype(np.uint8)

        # 6. Metrics -----------------------------------------------------
        total_px      = binary_mask.size
        mangrove_px   = int(np.sum(binary_mask))
        mangrove_conf = confidence_map[binary_mask == 1]

        metrics = {
            "total_area_ha":            float(total_px * pixel_area_ha),
            "mangrove_area_ha":         float(mangrove_px * pixel_area_ha),
            "mangrove_percentage":      float(mangrove_px / total_px * 100),
            "average_confidence":       float(np.mean(mangrove_conf)) if mangrove_px > 0 else 0.0,
            "high_confidence_pixels":   int(np.sum(confidence_map >= 0.8)),
            "medium_confidence_pixels": int(np.sum((confidence_map >= 0.6) & (confidence_map < 0.8))),
            "low_confidence_pixels":    int(np.sum((confidence_map >= confidence_threshold) & (confidence_map < 0.6))),
            "pixel_area_ha":            float(pixel_area_ha),
            "image_width":              int(original_shape[1]),
            "image_height":             int(original_shape[0]),
        }

        results = {
            "confidence_map": confidence_map,
            "binary_mask":    binary_mask,
            "metrics":        metrics,
            "metadata": {
                "source_file": tif_path,
                "timestamp":   datetime.now().isoformat(),
                "crs":         str(crs),
                "bounds":      list(bounds),
                "transform":   [transform[i] for i in range(9)],
                "threshold":   confidence_threshold,
            },
        }

        # 7. Save outputs ------------------------------------------------
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            profile = dict(driver="GTiff", height=original_shape[0],
                           width=original_shape[1], count=1,
                           crs=crs, transform=transform, compress="lzw")

            with rasterio.open(output_dir / "confidence_map.tif", "w",
                               dtype="float32", **profile) as dst:
                dst.write(confidence_map, 1)

            with rasterio.open(output_dir / "binary_mask.tif", "w",
                               dtype="uint8", **profile) as dst:
                dst.write(binary_mask, 1)

            # True-colour + overlay visualisation
            try:
                r, g, b = img_norm[:, :, 2], img_norm[:, :, 1], img_norm[:, :, 0]
                rgb_img = np.stack([r, g, b], axis=-1)
                overlay = np.zeros((*binary_mask.shape, 4), dtype=np.float32)
                overlay[binary_mask == 1] = [0.18, 0.80, 0.44, 0.50]  # teal-green

                fig, ax = plt.subplots(figsize=(10, 10))
                ax.imshow(rgb_img)
                ax.imshow(overlay)
                ax.set_title("Alaiyathi — Mangrove Detection", fontsize=14)
                ax.axis("off")
                jpg_path = output_dir / "mangrove_visualization.jpg"
                fig.savefig(jpg_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                results["metadata"]["visualization_jpg"] = str(jpg_path)
            except Exception as exc:
                print(f"[Alaiyathi] Visualisation failed: {exc}")

            with open(output_dir / "metrics.json", "w") as f:
                json.dump({"metrics": metrics, "metadata": results["metadata"]}, f, indent=2)

            print(f"[Alaiyathi] ✅ Results saved → {output_dir}")

        # 8. Summary -----------------------------------------------------
        _bar = "=" * 60
        print(f"\n{_bar}")
        print("ALAIYATHI — INFERENCE SUMMARY")
        print(_bar)
        print(f"Total Area:          {metrics['total_area_ha']:.2f} ha")
        print(f"Mangrove Area:       {metrics['mangrove_area_ha']:.2f} ha")
        print(f"Coverage:            {metrics['mangrove_percentage']:.2f} %")
        print(f"Avg Confidence:      {metrics['average_confidence']:.1%}")
        print(f"\nConfidence breakdown:")
        print(f"  High   (≥80%):     {metrics['high_confidence_pixels']:,} px")
        print(f"  Medium (60–80%):   {metrics['medium_confidence_pixels']:,} px")
        print(f"  Low    (50–60%):   {metrics['low_confidence_pixels']:,} px")
        print(_bar)

        return results
