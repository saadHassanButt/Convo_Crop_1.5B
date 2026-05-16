from huggingface_hub import snapshot_download

MODEL_ID = "apple/FastVLM-0.5B"
LOCAL_DIR = "FastVLM-0.5B"   # will be created in current directory

snapshot_download(
    repo_id=MODEL_ID,
    local_dir=LOCAL_DIR,
    local_dir_use_symlinks=False,  # important for portability
)

print("FastVLM-0.5B downloaded successfully to:", LOCAL_DIR)
