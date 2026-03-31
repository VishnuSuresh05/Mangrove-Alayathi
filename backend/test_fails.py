import sys
import traceback
from utils.preview import generate_true_color_preview
from core.inference import MangroveInference

tif1 = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/Project1/Maharastra-data/NonMangroves/NonMangrove13.tif"

print("--- Testing Preview ---")
try:
    generate_true_color_preview(tif1)
    print("Preview OK")
except Exception as e:
    traceback.print_exc()

print("\n--- Testing Inference ---")
try:
    model_path = "/home/gangeshwar/Documents/VISHNU's work/Mangrove-Research/mangrove_model_v2_20260212_105707/best_model_v2.keras"
    inferencer = MangroveInference(model_path)
    res = inferencer.predict_scene(tif1, output_dir="test_output")
    print("Inference OK")
except Exception as e:
    traceback.print_exc()
