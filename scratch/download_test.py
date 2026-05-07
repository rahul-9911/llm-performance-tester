from huggingface_hub import hf_hub_download
import os

repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf"

print(f"Downloading {filename} from {repo}...")
try:
    path = hf_hub_download(repo_id=repo, filename=filename)
    print(f"Model downloaded to: {path}")
except Exception as e:
    print(f"Error downloading model: {e}")
