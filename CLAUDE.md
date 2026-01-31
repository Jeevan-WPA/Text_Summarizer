# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a dual-mode text summarization system that supports:
- **Extractive** summarization using TextRank algorithm
- **Abstractive** summarization using fine-tuned T5 model
- **GPT-powered** summarization via OpenAI API
- FastAPI backend with multiple endpoints
- Streamlit frontend UI

## Environment Setup

1. Create and activate virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables (create `.env` from `.env.example`):
```bash
OPENAI_API_KEY=your-openai-api-key-here
```

## Running the Application

### Start FastAPI Backend
```bash
uvicorn api:app --reload
```
The API runs on `http://127.0.0.1:8000` by default.

### Run Streamlit UI
```bash
cd text_summarizer_ui
streamlit run app.py
```

## Architecture

### Core Components

**Backend (FastAPI)**
- `api.py` - Main FastAPI application with endpoints:
  - `POST /summarize` - Single mode summarization (extractive/abstractive/llm)
  - `POST /compare` - Compare all three methods with ROUGE scores
- Models are loaded once at server startup and reused across requests

**Summarization Engines**
- `extractive.py` - `TextRankSummarizer` class using TF-IDF + PageRank
- `abstractive.py` - `AbstractiveSummarizer` class using fine-tuned T5 model
- `gpt_summarizer.py` - `GptSummarizer` class using OpenAI API (model: gpt-4.1)

**Frontend (Streamlit)**
- `text_summarizer_ui/app.py` - Main UI with mode selection and comparison view
- `text_summarizer_ui/api_client.py` - HTTP client connecting to FastAPI backend

### Model Architecture

**T5 Model Location**
- Production model: `t5-small-final/` directory (fine-tuned weights)
- Training checkpoints: `t5-small-1070-colab/` directory
- Raw weights: `t5_weights_1.pt` (PyTorch state dict)

**T5 Model Details**
- Base model: T5-small
- Fine-tuned on: CNN/DailyMail dataset (20K training, 2K validation samples)
- Input format: "summarize: " + text
- Max input length: 512 tokens
- Max output length: 150 tokens
- Generation: beam search (num_beams=4)

**Abstractive Summarizer**
- Auto-detects CUDA availability and uses GPU if present
- Falls back to CPU if CUDA unavailable
- Model path configurable via `MODEL_PATH` parameter (defaults to "t5-small-final")

### Training Pipeline

**Training Notebook**
- `t5_abstractive_train.ipynb` - Complete T5 fine-tuning pipeline
- Dataset: CNN/DailyMail (Hugging Face datasets)
- Training setup:
  - 5 epochs
  - Batch size: 2 (per device) with gradient accumulation (4 steps)
  - Learning rate: 3e-4
  - Mixed precision (FP16)
  - ROUGE evaluation on validation set

**To Retrain the Model**
1. Open `t5_abstractive_train.ipynb`
2. Run all cells sequentially
3. Final model saved to `t5-small-final/` directory
4. Update `abstractive.py` if model path changes

## Data Flow

1. User inputs text in Streamlit UI
2. `api_client.py` sends HTTP POST to FastAPI
3. FastAPI routes to appropriate summarizer class
4. Summarizer returns text summary
5. For `/compare` endpoint: all three models run + ROUGE scores calculated (GPT used as reference)

## Important Notes

- OpenAI API key required for GPT summarization
- T5 model requires ~300MB disk space
- ROUGE scores in `/compare` use GPT summary as the target/reference
- Extractive summarizer uses `num_sentences=2` by default (configurable)
- All three summarizers return plain text (no special formatting)
