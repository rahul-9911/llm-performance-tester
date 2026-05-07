import subprocess
import re
import time
import psutil
import threading
import os
import requests
from huggingface_hub import HfApi, hf_hub_download

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

class ServerManager:
    def __init__(self, llama_server_path="llama-server"):
        self.llama_server_path = llama_server_path
        self.process = None
        self.logs = []
        self.port = 8080
        self.host = "127.0.0.1"

    def start_server(self, model_path, gpu_layers=0, ctx_size=2048, host="127.0.0.1", port=8080, **kwargs):
        if self.process:
            self.stop_server()
        
        # Build command
        cmd = [self.llama_server_path, "-m", model_path, "-ngl", str(gpu_layers), "-c", str(ctx_size), "--host", host, "--port", str(port)]
        
        if not kwargs.get('mmap', True): cmd.append("--no-mmap")
        if kwargs.get('mlock', False): cmd.append("--mlock")
        if kwargs.get('flash_attn', False): 
            cmd.extend(["--flash-attn", "on"])
        else:
            cmd.extend(["--flash-attn", "off"])
            
        if kwargs.get('n_cpu_moe', 0) > 0:
            cmd.extend(["--n-cpu-moe", str(kwargs.get('n_cpu_moe'))])
            
        self.port = port
        self.host = host
        
        print(f"\n--- 🚀 Starting Llama Server ---\nCommand: {' '.join(cmd)}\n")
        
        # We don't pipe stdout/stderr here so they go directly to the user's terminal
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL
        )
        return True

    def stop_server(self):
        if self.process:
            print("\n--- 🛑 Stopping Llama Server ---")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            return True
        return False

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def get_logs(self):
        return "Logs are now piped directly to your terminal."

class ApiBenchmarker:
    def __init__(self, base_url="http://127.0.0.1:8080"):
        self.base_url = base_url

    def run_speed_test(self, prompt="Summarize the benefits of local AI.", max_tokens=32):
        url = f"{self.base_url}/completion"
        data = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "stream": True
        }
        
        try:
            start_time = time.time()
            response = requests.post(url, json=data, stream=True, timeout=20)
            
            first_token_time = None
            tokens_count = 0
            
            for line in response.iter_lines():
                if line:
                    if first_token_time is None:
                        first_token_time = time.time() - start_time
                    tokens_count += 1
            
            total_time = time.time() - start_time
            tps = tokens_count / total_time if total_time > 0 else 0
            
            return {
                "tokens_per_sec": tps,
                "latency_first_token": first_token_time,
                "total_time": total_time,
                "tokens": tokens_count
            }
        except Exception as e:
            return {"error": str(e)}

class BenchmarkEngine:
    def __init__(self, llama_cli_path="llama-cli", llama_perp_path="llama-perplexity", llama_server_path="llama-server"):
        self.llama_cli_path = llama_cli_path
        self.llama_perp_path = llama_perp_path
        self.llama_server_path = llama_server_path
        self.peak_vram = 0.0
        self.peak_ram = 0.0
        self.stop_monitoring = False
        self.api = HfApi()
        
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
            except:
                pass

    def list_hf_files(self, repo_id):
        """List all .gguf files in a given Hugging Face repository with their sizes."""
        try:
            from huggingface_hub import list_repo_tree
            files = list_repo_tree(repo_id)
            return [{"filename": f.path, "size": f.size} for f in files if f.path.endswith(".gguf")]
        except Exception as e:
            print(f"Error fetching files: {e}")
            return []

    def get_gpu_memory(self):
        if not HAS_NVML: return 0.0
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / (1024**2)  # MB
        except: return 0.0

    def get_system_memory(self):
        return psutil.virtual_memory().used / (1024**2)  # MB

    def get_system_stats(self):
        """Return a dictionary of system resource utilization."""
        stats = {
            "cpu_pct": psutil.cpu_percent(interval=None),
            "ram": {
                "used": psutil.virtual_memory().used / (1024**3),
                "total": psutil.virtual_memory().total / (1024**3),
                "pct": psutil.virtual_memory().percent
            },
            "gpu": None
        }
        
        if HAS_NVML:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                stats["gpu"] = {
                    "name": pynvml.nvmlDeviceGetName(handle),
                    "used": info.used / (1024**3),
                    "total": info.total / (1024**3),
                    "pct": (info.used / info.total) * 100
                }
            except:
                pass
        return stats

    def monitor_memory(self):
        while not self.stop_monitoring:
            current_vram = self.get_gpu_memory()
            current_ram = self.get_system_memory()
            if current_vram > self.peak_vram:
                self.peak_vram = current_vram
            if current_ram > self.peak_ram:
                self.peak_ram = current_ram
            time.sleep(0.1)

    def run_inference_test(self, model_path, gpu_layers=0, ctx_size=2048, 
                           mmap=True, mlock=False, cache_type_k='f16', 
                           cache_type_v='f16', n_cpu_moe=0, flash_attn=False):
        
        if not os.path.exists(self.llama_cli_path):
            if subprocess.run(["which", self.llama_cli_path], capture_output=True).returncode != 0:
                return {"tokens_per_sec": 0.0, "vram_usage": 0.0, "ram_usage": 0.0, "raw_output": f"Error: {self.llama_cli_path} not found."}

        cmd = [
            self.llama_cli_path,
            "-m", model_path,
            "-ngl", str(gpu_layers),
            "-c", str(ctx_size),
            "-n", "32",
            "-p", "Summarize the importance of local LLMs for privacy and performance.",
            "--cache-type-k", cache_type_k,
            "--cache-type-v", cache_type_v,
        ]
        
        if not mmap: cmd.append("--no-mmap")
        if mlock: cmd.append("--mlock")
        if flash_attn: cmd.append("--flash-attn")
        if n_cpu_moe > 0:
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
            
        self.peak_vram = 0.0
        self.peak_ram = 0.0
        self.stop_monitoring = False
        
        start_vram = self.get_gpu_memory()
        start_ram = self.get_system_memory()
        
        monitor_thread = threading.Thread(target=self.monitor_memory)
        monitor_thread.start()
        
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
            stdout, stderr = process.communicate()
        finally:
            self.stop_monitoring = True
            monitor_thread.join()
        
        combined_output = stdout + stderr
        tps = 0.0
        tps_match = re.search(r"(\d+\.\d+) tokens per second", combined_output)
        if tps_match:
            tps = float(tps_match.group(1))
            
        return {
            "tokens_per_sec": tps,
            "vram_usage": self.peak_vram - start_vram if self.peak_vram > start_vram else 0.0,
            "ram_usage": self.peak_ram - start_ram if self.peak_ram > start_ram else 0.0,
            "raw_output": combined_output
        }

    def run_perplexity_test(self, model_path, dataset_path, gpu_layers=0, ctx_size=2048, cache_type_k='f16', cache_type_v='f16'):
        if not os.path.exists(self.llama_perp_path):
            if subprocess.run(["which", self.llama_perp_path], capture_output=True).returncode != 0:
                return 0.0

        cmd = [
            self.llama_perp_path,
            "-m", model_path,
            "-f", dataset_path,
            "-ngl", str(gpu_layers),
            "-c", str(ctx_size),
            "--cache-type-k", cache_type_k,
            "--cache-type-v", cache_type_v,
        ]
        
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
            stdout, stderr = process.communicate()
            combined_output = stdout + stderr
            
            perp = 0.0
            perp_match = re.search(r"PPL = (\d+\.\d+)", combined_output)
            if perp_match:
                perp = float(perp_match.group(1))
            return perp
        except Exception as e:
            print(f"Perplexity test failed: {e}")
            return 0.0
