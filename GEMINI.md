# LLM Hardware Benchmarker

An automated utility for benchmarking GGUF models on specific hardware to find the optimal balance between inference speed, output quality, and memory consumption.

## Core Architecture
- **Frontend**: Streamlit-based interactive dashboard.
- **Backend**: Python-driven orchestration using `subprocess` to interface with `llama.cpp`.
- **Metrics**: Real-time tracking of Tokens/Sec, Perplexity (Quality), VRAM, and System RAM.
- **Storage**: Local SQLite database (`benchmarks.db`) for result persistence and historical analysis.

## Key Files
- `app.py`: Main UI logic, model downloader, and visualization.
- `engine.py`: Benchmarking execution engine and hardware monitoring logic.
- `benchmarks.db`: SQLite database containing all test results.

## Foundational Mandates
1. **Surgical Changes**: Adhere to the Karpathy mode guidelines. Only touch code directly related to the task.
2. **Performance Integrity**: Always record peak memory usage (VRAM/RAM) using background monitoring threads to ensure accuracy.
3. **Metric Accuracy**: Parse `llama.cpp` logs strictly to capture `tokens per second` and `PPL` (Perplexity) without estimation.
4. **Environment Flexibility**: Allow users to specify custom paths for `llama-cli` and `llama-perplexity` binaries via the UI.

## Environment Setup
```bash
pip install streamlit huggingface-hub pynvml pandas plotly psutil
```
**Required Dependencies**:
- `llama-cli` (from `llama.cpp`)
- `llama-perplexity` (from `llama.cpp`)
- NVIDIA Drivers + NVML (for GPU memory tracking)

## Usage Workflow
1. Provide HF Repo/Filename.
2. Download model (cached via `huggingface_hub`).
3. Set NGL (GPU layers) range for Auto-Benchmark.
4. Execute and visualize the performance curve.
