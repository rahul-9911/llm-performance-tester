import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import time
from engine import BenchmarkEngine, ServerManager, ApiBenchmarker
import db_manager
import psutil

# --- Page Config & Styling ---
st.set_page_config(page_title="LLM Hardware Benchmarker", layout="wide", page_icon="🚀")

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white; }
    .stProgress .st-bo { background-color: #ff4b4b; }
    .metric-card { background-color: #161b22; padding: 20px; border-radius: 10px; border: 1px solid #30363d; text-align: center; }
    .status-badge { padding: 5px 10px; border-radius: 15px; font-weight: bold; }
    .status-online { background-color: #238636; color: white; }
    .status-offline { background-color: #da3633; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- Initialization ---
if 'engine' not in st.session_state:
    st.session_state.engine = BenchmarkEngine()
    st.session_state.server_manager = ServerManager()
    db_manager.init_db()

# --- Sidebar: Global Settings ---
with st.sidebar:
    st.title("⚙️ Global Settings")
    # Search for binaries if they exist in llama.cpp/build/bin
    default_cli = os.path.abspath("llama.cpp/build/bin/llama-cli") if os.path.exists("llama.cpp/build/bin/llama-cli") else "llama-cli"
    default_perp = os.path.abspath("llama.cpp/build/bin/llama-perplexity") if os.path.exists("llama.cpp/build/bin/llama-perplexity") else "llama-perplexity"
    default_server = os.path.abspath("llama.cpp/build/bin/llama-server") if os.path.exists("llama.cpp/build/bin/llama-server") else "llama-server"

    llama_cli = st.text_input("Llama CLI Binary", default_cli)
    llama_perp = st.text_input("Llama Perplexity Binary", default_perp)
    llama_server = st.text_input("Llama Server Binary", default_server)
    
    st.session_state.engine.llama_cli_path = llama_cli
    st.session_state.engine.llama_perp_path = llama_perp
    st.session_state.server_manager.llama_server_path = llama_server
    
    st.divider()
    st.header("📦 Model Downloader")
    repo_id = st.text_input("HF Repo ID", "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    
    if st.button("🔍 List Files"):
        with st.spinner("Fetching files..."):
            files = st.session_state.engine.list_hf_files(repo_id)
            if files:
                st.session_state.available_files = files
                st.success(f"Found {len(files)} GGUF files.")
            else:
                st.error("No GGUF files found or repo is private.")

    if 'available_files' in st.session_state:
        # Create a display list: "filename (size GB)"
        display_options = {f"{f['filename']} ({f['size'] / (1024**3):.2f} GB)": f['filename'] for f in st.session_state.available_files}
        selected_display = st.selectbox("Select GGUF File", options=list(display_options.keys()))
        selected_file = display_options[selected_display]

        if st.button("📥 Download/Load Model"):
            with st.spinner(f"Downloading {selected_file}..."):
                try:
                    from huggingface_hub import hf_hub_download
                    path = hf_hub_download(repo_id=repo_id, filename=selected_file)
                    st.session_state.model_path = path
                    st.session_state.model_repo = repo_id
                    st.session_state.model_file = selected_file
                    st.success(f"Model ready: {selected_file}")
                except Exception as e:
                    st.error(f"Download failed: {e}")

    st.divider()
    st.header("🖥️ System Status")
    stats_container = st.empty()

    def update_stats():
        stats = st.session_state.engine.get_system_stats()
        with stats_container.container():
            def progress_bar(label, pct, value_text, color="#00d1ff"):
                st.markdown(f"""
                    <div style="margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                            <span style="font-size: 0.9em; font-weight: bold; color: #8b949e;">{label}</span>
                            <span style="font-size: 0.9em; font-weight: bold; color: {color};">{value_text}</span>
                        </div>
                        <div style="background-color: #30363d; border-radius: 5px; height: 8px; width: 100%;">
                            <div style="background-color: {color}; height: 8px; width: {pct}%; border-radius: 5px; box-shadow: 0 0 10px {color}88;"></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            progress_bar("CPU UTILIZATION", stats['cpu_pct'], f"{stats['cpu_pct']}%", "#ff4b4b")
            
            ram = stats['ram']
            progress_bar("SYSTEM RAM", ram['pct'], f"{ram['used']:.1f} / {ram['total']:.1f} GB", "#00d1ff")
            
            if stats['gpu']:
                gpu = stats['gpu']
                progress_bar(f"GPU VRAM ({gpu['name'][:15]}...)", gpu['pct'], f"{gpu['used']:.1f} / {gpu['total']:.1f} GB", "#238636")
            else:
                st.info("No GPU detected")

    update_stats()
    if st.button("🔄 Refresh Stats"):
        st.rerun()

# --- Main UI Tabs ---
tab_dash, tab_server, tab_info = st.tabs([
    "📊 Dashboard", "🚀 Server & Test", "ℹ️ System Info"
])

# --- Tab: Dashboard ---
with tab_dash:
    st.title("🚀 Performance Dashboard")
    
    # Server Status Overview
    is_running = st.session_state.server_manager.is_running()
    status_class = "status-online" if is_running else "status-offline"
    status_text = "ONLINE" if is_running else "OFFLINE"
    st.markdown(f"**API Status:** <span class='status-badge {status_class}'>{status_text}</span>", unsafe_allow_html=True)
    if is_running:
        st.info(f"Endpoint: http://{st.session_state.server_manager.host}:{st.session_state.server_manager.port}")

    import sqlite3
    conn = sqlite3.connect(db_manager.DB_NAME)
    df = pd.read_sql_query("SELECT * FROM results ORDER BY timestamp DESC", conn)
    conn.close()

    if not df.empty:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Tests", len(df))
        col2.metric("Max TPS", f"{df['tokens_per_sec'].max():.2f}")
        col3.metric("Best Perplexity", f"{df[df['perplexity'] > 0]['perplexity'].min():.2f}")
        col4.metric("Peak VRAM (MB)", f"{df['vram_peak'].max():.0f}")

        st.divider()
        st.subheader("🎯 Performance Analysis")
        dash_col1, dash_col2 = st.columns(2)
        
        with dash_col1:
            st.write("**Quality vs. Speed (Pareto Analysis)**")
            df_plot = df[(df['tokens_per_sec'] > 0) & (df['perplexity'] > 0)].copy()
            if not df_plot.empty:
                fig = px.scatter(df_plot, x="tokens_per_sec", y="perplexity", 
                                 color="model_file", hover_data=["device", "params_json"],
                                 labels={"tokens_per_sec": "Speed (TPS)", "perplexity": "Quality (PPL)"})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run 'Auto-Sweeps' to populate quality vs speed data.")
        
        with dash_col2:
            st.write("**CPU vs. GPU Benchmark Comparison**")
            df_hw = df[df['device'].isin(['CPU', 'GPU'])].copy()
            if not df_hw.empty:
                fig_hw = px.box(df_hw, x='device', y='tokens_per_sec', color='device',
                                 points="all", labels={"tokens_per_sec": "Speed (TPS)", "device": "Backend"})
                st.plotly_chart(fig_hw, use_container_width=True)
            else:
                st.info("Run 'Hardware Battle' in Auto-Sweeps to compare backends.")

        st.subheader("📜 Recent Benchmarks")
        st.dataframe(df[['timestamp', 'model_file', 'device', 'tokens_per_sec', 'perplexity', 'vram_peak']].head(10), use_container_width=True)
        if st.button("🗑️ Clear History"):
            db_manager.clear_results()
            st.rerun()
    else:
        st.info("Welcome! Start by downloading a model and running a benchmark.")

# --- Tab: Server & Test ---
with tab_server:
    st.title("🚀 Model Server & Performance Test")
    if 'model_path' not in st.session_state:
        st.warning("Please select and download a model in the sidebar first.")
    else:
        col_ctrl, col_test = st.columns([1, 1])
        
        with col_ctrl:
            st.subheader("🛠️ Server Configuration")
            ngl = st.slider("GPU Layers (ngl)", 0, 128, 33, key="s_ngl")
            ctx = st.select_slider("Context Size", options=[512, 1024, 2048, 4096, 8192, 16384], value=2048, key="s_ctx")
            
            with st.expander("Advanced Settings"):
                sub_col1, sub_col2 = st.columns(2)
                with sub_col1:
                    mmap = st.checkbox("Use mmap", value=True, key="s_mmap")
                    flash = st.checkbox("Flash Attention", value=True, key="s_flash")
                with sub_col2:
                    mlock = st.checkbox("Use mlock", value=False, key="s_mlock")
                    cpu_moe = st.number_input("MoE CPU Threads", 0, 32, 0, key="s_moe")

            host = st.text_input("Host", "127.0.0.1", key="s_host")
            port = st.number_input("Port", 1024, 65535, 8080, key="s_port")
            
            if not st.session_state.server_manager.is_running():
                if st.button("🚀 Start Model Server", type="primary"):
                    kwargs = {"mmap": mmap, "mlock": mlock, "flash_attn": flash, "n_cpu_moe": cpu_moe}
                    st.session_state.server_manager.start_server(
                        st.session_state.model_path, ngl, ctx, host, port, **kwargs
                    )
                    st.rerun()
            else:
                if st.button("🛑 Stop Model Server"):
                    st.session_state.server_manager.stop_server()
                    st.rerun()

        with col_test:
            st.subheader("⚡ Quick Performance Test")
            if st.session_state.server_manager.is_running():
                api_url = f"http://{host}:{port}"
                test_prompt = st.text_area("Prompt", "Summarize the benefits of local LLMs.", height=100)
                max_tokens = st.number_input("Max Tokens", 1, 4096, 128)
                
                if st.button("▶️ Run Test"):
                    bench = ApiBenchmarker(api_url)
                    with st.spinner("Testing..."):
                        res = bench.run_speed_test(test_prompt, max_tokens)
                        if "error" in res:
                            st.error(f"Error: {res['error']}")
                        else:
                            st.success("Test Complete!")
                            m1, m2 = st.columns(2)
                            m1.metric("Tokens/Sec", f"{res['tokens_per_sec']:.2f}")
                            m2.metric("Latency", f"{res['latency_first_token']:.3f}s")
                            
                            # Log to DB
                            db_manager.add_result(st.session_state.model_repo, st.session_state.model_file, 
                                                  {"ngl": ngl, "ctx": ctx, "api_test": True}, 
                                                  res['tokens_per_sec'], 0.0, 0.0, 0.0, "GPU" if ngl > 0 else "CPU")
            else:
                st.info("Start the server to enable testing.")

        st.divider()
        if st.session_state.server_manager.is_running():
            st.success(f"Server is active at http://{host}:{port}")
            st.info("💡 Logs and real-time stats are being printed to your terminal window.")
        else:
            st.info("Start the server to see endpoint details.")

# --- Tab: Info ---
with tab_info:
    st.title("🖥️ System Hardware")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Total RAM:**", f"{psutil.virtual_memory().total / (1024**3):.2f} GB")
        st.write("**CPU Count:**", os.cpu_count())
    with col2:
        if st.session_state.engine.get_gpu_memory() > 0:
            st.write("**GPU VRAM Usage:**", f"{st.session_state.engine.get_gpu_memory():.0f} MB")
        else:
            st.write("**GPU Detected:** No")
