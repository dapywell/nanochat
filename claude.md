# Nanochat

Nanochat is a minimal, full-stack implementation of a ChatGPT-like LLM that can be trained end-to-end on a single 8XH100 GPU node in ~4 hours for ~$100. Created by Andrej Karpathy as the capstone project for the LLM101n course.

## Project Structure

```
nanochat/          # Core library
  gpt.py           # GPT Transformer architecture (rotary embeddings, GQA, Flash Attention 3)
  engine.py        # Inference engine with KV cache
  tokenizer.py     # BPE tokenizer (GPT-4 style)
  dataloader.py    # Distributed tokenizing data loader
  adamw.py         # Distributed AdamW optimizer
  muon.py          # Distributed Muon optimizer
  execution.py     # Python code execution tool
  ui.html          # ChatGPT-like web frontend

scripts/           # Training, evaluation, and inference scripts
  base_train.py    # Base model pretraining
  mid_train.py     # Midtraining with special tokens
  chat_sft.py      # Supervised finetuning
  chat_rl.py       # Reinforcement learning (optional)
  chat_eval.py     # Model evaluation
  chat_web.py      # FastAPI web server
  chat_cli.py      # CLI chat interface
  tok_train.py     # Tokenizer training

runs/              # Shell scripts for full training pipelines
tasks/             # Evaluation tasks (ARC, GSM8K, MMLU, HumanEval, etc.)
dev/               # Development utilities and notebooks
tests/             # Unit and integration tests
```

## Training Pipeline

```
Tokenization → Base Pretraining → Midtraining → SFT → RL (optional) → Evaluation/Serving
```

## Key Technologies

- **Python 3.10+**, **PyTorch 2.9+** with CUDA 12.8
- **Flash Attention 3** (Hopper+ GPUs) with SDPA fallback
- **FastAPI/Uvicorn** for web serving
- **Weights & Biases** for experiment tracking

## Common Commands

```bash
# Run the full training pipeline (~4 hours on 8XH100)
./runs/speedrun.sh

# Start web chat interface
python scripts/chat_web.py --ckpt_dir logs/speedrun

# CLI chat
python scripts/chat_cli.py --ckpt_dir logs/speedrun

# Run evaluation
python scripts/chat_eval.py --ckpt_dir logs/speedrun

# Train tokenizer
python scripts/tok_train.py
```

## Development

- Dependencies managed with `uv` (see `pyproject.toml`)
- Tests in `/tests` directory
- Model checkpoints saved to `logs/` directory

## Design Principles

1. **Minimal & Hackable**: Clean, readable code over feature bloat
2. **Single Codebase**: Complete pipeline in one repo
3. **Dependency Lite**: Only essential packages
4. **Accessible**: Budget <$1000, ~4 hour training runs
