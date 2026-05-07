# LLM Hardware Benchmarker User Guide

This guide provides a comprehensive overview of how to set up, configure, and test models using the LLM Hardware Benchmarker.

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have the following installed on your system:
- **Python 3.10+**
- **NVIDIA Drivers + NVML** (for GPU tracking)
- **llama.cpp binaries**: Specifically `llama-server`. By default, the app looks in `llama.cpp/build/bin/`.

### 2. Installation
Clone the repository and install the Python dependencies:
```bash
pip install streamlit huggingface-hub pynvml pandas plotly psutil requests
```

### 3. Launching the App
Run the Streamlit dashboard from the project root:
```bash
streamlit run app.py
```

---

## ⚙️ Configuration Parameters

When starting a Model Server, you can adjust several key parameters to see how they impact performance:

### Hardware Settings
- **GPU Layers (ngl)**: The number of model layers to offload to the GPU. 
    - `0`: Run entirely on CPU.
    - `33+`: Typical for small models to fit entirely on GPU.
    - *Impact*: Higher NGL significantly increases TPS but consumes more VRAM.
- **Context Size (ctx)**: The maximum number of tokens the model can "remember" or process at once.
    - *Impact*: Larger context sizes require more RAM/VRAM.

### Model Downloader
- **HF Repo ID**: The Hugging Face repository containing GGUF files (e.g., `unsloth/Llama-3.2-1B-Instruct-GGUF`).
- **File Selection**: When you list files, the app displays the **file size in GB** next to each quantization. This helps you estimate if the model will fit in your available VRAM before downloading.
- **Flash Attention**: A high-speed attention mechanism.
    - *Impact*: Reduces memory usage and increases speed on supported GPUs.
- **Use mmap**: Allows the model to be mapped into memory without loading the entire file.
    - *Impact*: Faster startup, but can be slower on some systems.
- **Use mlock**: Locks the model in RAM to prevent it from being swapped to disk.
    - *Impact*: Improves performance consistency but requires enough physical RAM.
- **MoE CPU Threads**: Number of threads to use for Mixture of Experts (MoE) calculations on the CPU.

### Network Settings
- **Host**: The IP address the server will bind to (`127.0.0.1` for local only, `0.0.0.0` for network access).
- **Port**: The port number (default `8080`).

---

## ⚡ Testing & Connectivity

Once the server status shows **ONLINE**, you can connect to it using several methods:

### 1. Internal Tester (Streamlit)
Navigate to the **Server & Test** tab. Use the "Quick Performance Test" panel to send a prompt. This will automatically calculate:
- **Tokens/Sec (TPS)**: Inference speed.
- **Latency**: Time to first token.

### 2. Direct API via `curl`
Use the command line to send a raw JSON request:
```bash
curl http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain Quantum Computing in one sentence.",
    "n_predict": 64
  }'
```

### 3. Python Integration
Perfect for custom benchmarking scripts:
```python
import requests

response = requests.post(
    "http://127.0.0.1:8080/completion",
    json={"prompt": "Hello world!", "n_predict": 10}
)
print(response.json()['content'])
```

### 4. Terminal Monitoring
When the server is running, you can monitor the raw output directly in your terminal window. This provides real-time information about:
- **Prompt Evaluation Speed** (Prefill)
- **Token Generation Speed** (Decode)
- **Internal Server Events** and error messages.

---

## 📊 Monitoring Performance

Keep an eye on the **System Status** sidebar while running tests:
- **CPU Usage**: Watch for spikes during prompt processing.
- **RAM**: Ensure you aren't hitting swap (percentage should stay below 90%).
- **GPU VRAM**: Crucial for large models. If VRAM fills up, the server may crash or fallback to CPU.

All test results are automatically logged to the **Dashboard** tab, where you can compare different configurations over time.
