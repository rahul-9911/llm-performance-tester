import time
import os
import subprocess
from engine import BenchmarkEngine, ServerManager, ApiBenchmarker
from huggingface_hub import hf_hub_download

def test_workflow():
    print("--- 🚀 Starting Final Verification ---")
    
    # 1. Download a tiny model
    repo_id = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    
    print(f"📥 Downloading {filename}...")
    model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"✅ Model downloaded to: {model_path}")
    
    # 2. Setup Engine & Server
    # Find binary
    llama_server = os.path.abspath("llama.cpp/build/bin/llama-server")
    if not os.path.exists(llama_server):
        llama_server = "llama-server" # Fallback to system path
        
    engine = BenchmarkEngine()
    server = ServerManager(llama_server_path=llama_server)
    
    # 3. Check System Stats
    print("\n🖥️ Checking System Stats...")
    stats = engine.get_system_stats()
    print(f"CPU: {stats['cpu_pct']}%")
    print(f"RAM: {stats['ram']['used']:.2f}/{stats['ram']['total']:.2f} GB ({stats['ram']['pct']}%)")
    if stats['gpu']:
        print(f"GPU: {stats['gpu']['name']} - {stats['gpu']['used']:.2f}/{stats['gpu']['total']:.2f} GB")
    else:
        print("GPU: Not Detected")
    
    # 4. Start Server
    port = 8081 # Use non-default port
    print(f"\n🚀 Starting Model Server on port {port}...")
    success = server.start_server(model_path, gpu_layers=0, ctx_size=512, port=port)
    
    if success:
        print("⏳ Waiting for server to initialize...")
        time.sleep(5) # Give it some time to load
        
        if server.is_running():
            print("✅ Server is ONLINE.")
            
            # 5. Run API Test
            print("\n⚡ Running Performance Test...")
            bench = ApiBenchmarker(f"http://127.0.0.1:{port}")
            res = bench.run_speed_test("Explain gravity in one sentence.", max_tokens=20)
            
            if "error" in res:
                print(f"❌ Test Failed: {res['error']}")
            else:
                print(f"✅ Test Success!")
                print(f"   TPS: {res['tokens_per_sec']:.2f}")
                print(f"   Latency: {res['latency_first_token']:.3f}s")
            
            # 6. Check Logs
            print("\n📟 Last 5 lines of Server Logs:")
            logs = server.get_logs().split("\n")
            for line in logs[-5:]:
                print(f"   {line}")
        else:
            print("❌ Server failed to start.")
            print(server.get_logs())
            
        # 7. Stop Server
        print("\n🛑 Stopping Server...")
        server.stop_server()
        if not server.is_running():
            print("✅ Server stopped successfully.")
        else:
            print("❌ Failed to stop server.")
    else:
        print("❌ Failed to initiate server start.")

if __name__ == "__main__":
    try:
        test_workflow()
    except Exception as e:
        print(f"💥 Verification crashed: {e}")
