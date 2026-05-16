# Load model directly
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("google/paligemma-3b-pt-224")
model = AutoModelForImageTextToText.from_pretrained("google/paligemma-3b-pt-224")