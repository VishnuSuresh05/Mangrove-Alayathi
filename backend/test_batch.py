import sys, os
import numpy as np
from core.inference import MangroveInference

model_path = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/mangrove_model_v2_20260212_105707/best_model_v2.keras"
inferencer = MangroveInference(model_path)

m_dir = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/Mangroves/"
n_dir = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/NonMangroves/"

def test_dir(d, label):
    files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith('.tif')][:5]
    for f in files:
        res = inferencer.predict_scene(f)
        # res['confidence_map'] is already inverted in the new code (1.0 - raw_map)
        # so raw_map = 1.0 - res['confidence_map']
        raw = 1.0 - res['confidence_map'].mean()
        print(f"{label} -> {os.path.basename(f)}: model_raw_output={raw:.3f}")

print("Testing Mangroves:")
test_dir(m_dir, "M")
print("Testing Non-Mangroves:")
test_dir(n_dir, "NM")
