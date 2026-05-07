from engine import BenchmarkEngine
import db_manager
import os

# Paths
llama_cli = os.path.abspath("llama.cpp/build/bin/llama-cli")
llama_perp = os.path.abspath("llama.cpp/build/bin/llama-perplexity")
model_path = "/home/rahul/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf"
dataset_path = "test_data.txt"

# Create dummy dataset
with open(dataset_path, "w") as f:
    f.write("The quick brown fox jumps over the lazy dog. " * 20)

print(f"--- Full End-to-End Test ---")
print(f"Model: {model_path}")
print(f"CLI: {llama_cli}")

# Initialize
engine = BenchmarkEngine(llama_cli, llama_perp)
db_manager.init_db()

# 1. Inference Test
print("\n[1/2] Running Inference Speed Test...")
res = engine.run_inference_test(model_path, gpu_layers=0, ctx_size=512)
if res['tokens_per_sec'] > 0:
    print(f"✅ Speed: {res['tokens_per_sec']:.2f} tok/s")
    print(f"VRAM Peak: {res['vram_usage']:.0f} MB")
    print(f"RAM Peak: {res['ram_usage']:.0f} MB")
else:
    print("❌ Inference Test Failed.")
    # print(res['raw_output'])

# 2. Perplexity Test
print("\n[2/2] Running Perplexity Quality Test...")
ppl = engine.run_perplexity_test(model_path, dataset_path, gpu_layers=0, ctx_size=512)
if ppl > 0:
    print(f"✅ Perplexity: {ppl:.4f}")
else:
    print("❌ Perplexity Test Failed.")

# Save results
if res['tokens_per_sec'] > 0 or ppl > 0:
    params = {"ngl": 0, "ctx": 512, "test": "full_e2e"}
    db_manager.add_result("Qwen/Qwen2.5-0.5B", "qwen2.5-0.5b-instruct-q4_k_m.gguf", params, res['tokens_per_sec'], ppl, res['vram_usage'], res['ram_usage'])
    print("\n✅ Results saved to benchmarks.db")

print("\n--- Test Complete ---")
