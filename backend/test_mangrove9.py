import sys
from core.inference import MangroveInference

tif2 = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/Mangroves/Mangrove9.tif"

model_path = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/mangrove_model_v2_20260212_105707/best_model_v2.keras"
inferencer = MangroveInference(model_path)
res = inferencer.predict_scene(tif2, output_dir="test_output2")
print("Mangrove9 output completed.")
