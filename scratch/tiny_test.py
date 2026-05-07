from engine import BenchmarkEngine
import os

llama_cli = os.path.abspath("llama.cpp/build/bin/llama-cli")
model_path = "/home/rahul/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf"

engine = BenchmarkEngine(llama_cli, "")
print("Running 1-token test...")
res = engine.run_inference_test(model_path, gpu_layers=0, ctx_size=128)
print(f"TPS: {res['tokens_per_sec']}")
