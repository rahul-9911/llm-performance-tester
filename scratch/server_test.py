from engine import ServerManager, ApiBenchmarker
import time
import os

# Paths
llama_server = os.path.abspath("llama.cpp/build/bin/llama-server")
model_path = "/home/rahul/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf"

if not os.path.exists(model_path):
    print("Model not found. Please run download_test.py first.")
    exit(1)

sm = ServerManager(llama_server)
print("Starting server...")
sm.start_server(model_path, gpu_layers=33, port=8080)

# Wait for server to be ready
print("Waiting for server to initialize...")
max_retries = 30
ready = False
for i in range(max_retries):
    if sm.is_running():
        # Check logs for "HTTP server listening"
        logs = sm.get_logs()
        if "server is listening" in logs:
            ready = True
            print("Server is ready!")
            break
    time.sleep(1)

if not ready:
    print(f"Server failed to start or timeout. Sm.is_running(): {sm.is_running()}")
    print("Full Logs Captured:")
    print(sm.get_logs())
    sm.stop_server()
    exit(1)

print("Running API Benchmarking test...")
ab = ApiBenchmarker("http://127.0.0.1:8080")
res = ab.run_speed_test("Explain quantum computing in one sentence.", max_tokens=16)

if "error" in res:
    print(f"Benchmark failed: {res['error']}")
else:
    print(f"Success!")
    print(f"TPS: {res['tokens_per_sec']:.2f}")
    print(f"Latency: {res['latency_first_token']:.3f}s")

print("Stopping server...")
sm.stop_server()
print("Done.")
