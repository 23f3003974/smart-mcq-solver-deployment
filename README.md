# Smart MCQ Solver (RAG + Qwen 2.5 7B)

A Retrieval-Augmented Generation (RAG) system engineered to solve complex scientific multiple-choice questions. It utilizes a 4-bit quantized Qwen-2.5-7B LLM, Hybrid Search (FAISS + BM25), Cross-Encoder reranking, and Test-Time Augmentation (TTA) to mitigate positional bias.

## System Architecture & Live Demo

Due to recent Hugging Face platform restrictions on free Python-backed spaces, this application is hosted on a local GPU and exposed to the public internet securely via an ngrok tunnel.

### Execution Walkthrough

[Click here to watch the Video Demonstration](https://drive.google.com/file/d/1gDmFwNy6m7NysrYvtAYQf1BncTV1U0XE/view?usp=sharing)

## Tech Stack

- __LLM Arbiter:__ `Qwen/Qwen2.5-7B-Instruct` (4-bit precision via bitsandbytes)
- __Dense Retrieval:__ `SentenceTransformers` (`all-MiniLM-L6-v2`) + `faiss-cpu`
- __Sparse Retrieval__: `rank_bm25`
- __Reranker:__ `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`)
- __Frontend / Tunneling:__ `gradio` + `ngrok`

## Installation & Setup

This project uses `uv` for ultra-fast dependency management.

## 1. Environment Setup

```bash
uv venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
```

## 2. Install Dependencies

___(Note: A timeout override is used to accommodate the large PyTorch binaries)___

```bash
UV_HTTP_TIMEOUT=600 uv pip install -r requirements.txt
```

Core Dependencies (requirements.txt):

```text
torch
transformers
gradio
accelerate
bitsandbytes
sentence-transformers
faiss-cpu
rank-bm25
```

### Running the Application

#### 1. Start the Local Server

Launch the Gradio application to load the quantized model into VRAM.

```bash
uv run app.py
```

#### 2. Expose to the Internet

In a separate terminal, route the local port (7860) through ngrok to generate a live public URL.

```bash
ngrok http 7860
```
