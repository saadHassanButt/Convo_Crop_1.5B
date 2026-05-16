# Load model directly
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-Embedding-2B")
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-Embedding-2B")