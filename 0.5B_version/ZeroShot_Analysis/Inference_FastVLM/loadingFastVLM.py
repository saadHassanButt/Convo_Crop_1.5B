import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM

IMAGE_TOKEN_INDEX = -200  # what the model code looks for

# Global cache (so it loads once per process)
_MODEL = None
_TOK = None

def load_fastvlm(local_model_dir: str):
    """
    Load FastVLM from a local directory. This will NOT download if the folder exists.
    """
    global _MODEL, _TOK
    if _MODEL is not None and _TOK is not None:
        return _TOK, _MODEL

    _TOK = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=True)

    _MODEL = AutoModelForCausalLM.from_pretrained(
        local_model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,  # forces local load (no internet fetch)
    )
    _MODEL.eval()
    return _TOK, _MODEL


def fastvlm_generate(
    image_path: str,
    prompt: str,
    local_model_dir: str,
    max_new_tokens: int = 128,
) -> str:
    tok, model = load_fastvlm(local_model_dir)

    # Build chat -> render string so we can place <image> exactly (HF pattern)
    messages = [{"role": "user", "content": f"<image>\n{prompt}"}]
    rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    pre, post = rendered.split("<image>", 1)

    # Tokenize around image token (no extra specials)
    pre_ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tok(post, return_tensors="pt", add_special_tokens=False).input_ids

    # Splice in image token
    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
    attention_mask = torch.ones_like(input_ids, device=model.device)

    # Image preprocessing via model's processor
    img = Image.open(image_path).convert("RGB")
    px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
    px = px.to(model.device, dtype=model.dtype)

    # Generate
    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=px,
            max_new_tokens=max_new_tokens,
        )

    # If you want only the assistant continuation, you can slice, but simple decode works
    return tok.decode(out[0], skip_special_tokens=True)
import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM

IMAGE_TOKEN_INDEX = -200  # what the model code looks for

# Global cache (so it loads once per process)
_MODEL = None
_TOK = None


def load_fastvlm(local_model_dir: str):
    """
    Load FastVLM from a local directory. This will NOT download if the folder exists.
    """
    global _MODEL, _TOK
    if _MODEL is not None and _TOK is not None:
        return _TOK, _MODEL

    _TOK = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=True)

    _MODEL = AutoModelForCausalLM.from_pretrained(
        local_model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,  # forces local load (no internet fetch)
    )
    _MODEL.eval()
    return _TOK, _MODEL


def fastvlm_generate(
    image_path: str,
    prompt: str,
    local_model_dir: str,
    max_new_tokens: int = 128,
) -> str:
    tok, model = load_fastvlm(local_model_dir)

    # Build chat -> render string so we can place <image> exactly (HF pattern)
    messages = [{"role": "user", "content": f"<image>\n{prompt}"}]
    rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    pre, post = rendered.split("<image>", 1)

    # Tokenize around image token (no extra specials)
    pre_ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tok(post, return_tensors="pt", add_special_tokens=False).input_ids

    # Splice in image token
    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
    attention_mask = torch.ones_like(input_ids, device=model.device)

    # Image preprocessing via model's processor
    img = Image.open(image_path).convert("RGB")
    px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
    px = px.to(model.device, dtype=model.dtype)

    # Generate
    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=px,
            max_new_tokens=max_new_tokens,
        )

    # If you want only the assistant continuation, you can slice, but simple decode works
    return tok.decode(out[0], skip_special_tokens=True)
