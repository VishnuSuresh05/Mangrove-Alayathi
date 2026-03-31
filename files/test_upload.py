"""
Alaiyathi — CLI test client
Usage:
    python test_upload.py path/to/scene.tif [confidence_threshold]
"""

import sys
import os
import json
import requests

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")


def check_health():
    r = requests.get(f"{API_BASE}/api/health", timeout=5)
    r.raise_for_status()
    data = r.json()
    print(f"✅ API healthy | model_loaded={data['model_loaded']}")
    return data["model_loaded"]


def preview(tif_path: str):
    print(f"\n📷 Requesting true-colour preview for {tif_path} …")
    with open(tif_path, "rb") as f:
        r = requests.post(
            f"{API_BASE}/api/preview",
            files={"file": (os.path.basename(tif_path), f, "image/tiff")},
            timeout=60,
        )
    r.raise_for_status()
    b64 = r.json().get("preview_b64", "")
    print(f"   Preview received ({len(b64) // 1024} KB base64)")
    return b64


def predict(tif_path: str, threshold: float = 0.5):
    print(f"\n🌿 Running mangrove inference on {tif_path} …")
    with open(tif_path, "rb") as f:
        r = requests.post(
            f"{API_BASE}/api/predict",
            files={"file": (os.path.basename(tif_path), f, "image/tiff")},
            params={"confidence_threshold": threshold},
            timeout=600,
        )
    r.raise_for_status()
    data = r.json()
    print("\n✅ Inference complete!")
    print(json.dumps(data["metrics"], indent=4))
    return data


if __name__ == "__main__":
    tif  = sys.argv[1] if len(sys.argv) > 1 else "Maharastra-data/Mangroves/Mangrove0.tif"
    thr  = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    if not os.path.exists(tif):
        print(f"❌ File not found: {tif}")
        sys.exit(1)

    try:
        check_health()
        preview(tif)
        predict(tif, thr)
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to {API_BASE}. Is the server running?")
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP error: {e}\n{e.response.text}")
        sys.exit(1)
