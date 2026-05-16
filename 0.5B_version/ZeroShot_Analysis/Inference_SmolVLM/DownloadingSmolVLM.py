from huggingface_hub import snapshot_download

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
LOCAL_DIR = "SmolVLM-256M-Instruct"  # downloads into this folder

snapshot_download(
    repo_id=MODEL_ID,
    local_dir=LOCAL_DIR,
    local_dir_use_symlinks=False,
)

print("Downloaded to:", LOCAL_DIR)
