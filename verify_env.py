import simpleitk
import pydicom
import timm
from transformers import AutoModel
import sys

print(f"Python version: {sys.version}")
print(f"timm version: {timm.__version__}")
print(f"pydicom version: {pydicom.__version__}")
try:
    print(f"simpleitk version: {simpleitk.Version()}")
except:
    print("simpleitk imported but version check failed/different API")

print("\nAttempting to load RadJEPA model from Hugging Face...")
try:
    model = AutoModel.from_pretrained("AIDElab-IITBombay/RadJEPA", trust_remote_code=True)
    print("SUCCESS: Model loaded successfully!")
    print(model)
except Exception as e:
    print(f"FAILURE: Model load failed: {e}")
