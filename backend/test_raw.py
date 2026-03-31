import sys
import numpy as np
from core.inference import MangroveInference

tif1 = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/NonMangroves/NonMangrove13.tif"
tif2 = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/Mangroves/Mangrove9.tif"

model_path = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/mangrove_model_v2_20260212_105707/best_model_v2.keras"
inferencer = MangroveInference(model_path)

for tif in [tif1, tif2]:
    print(f"\nProcessing {tif}...")
    res = inferencer.predict_scene(tif)
    print("Mask max:", res['binary_mask'].max(), "min:", res['binary_mask'].min())
    print("Conf mean:", res['confidence_map'].mean())
