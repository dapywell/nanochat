# CLAUDE.md - Nanochat Project Guide

## Project Overview

Nanochat is a minimal, clean, full-stack LLM implementation designed to be hackable and runnable end-to-end on a single 8-GPU node (~$100-$1000 budget). Created by Andrej Karpathy as the capstone project for LLM101n.

## Quick Commands

### Setup & Dependencies
```bash
uv sync                    # Install all dependencies
uv sync --extra gpu        # With GPU support
uv sync --group dev        # With dev dependencies (pytest)
```

### Training Pipeline
```bash
# Full speedrun (~4 hours on 8xH100)
bash runs/speedrun.sh

# Individual stages with torchrun
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=20
torchrun --standalone --nproc_per_node=8 -m scripts.mid_train
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl
```

### Inference
```bash
python -m scripts.chat_cli                 # Interactive CLI
python -m scripts.chat_cli -p "prompt"     # Single prompt
python -m scripts.chat_web                 # Web UI (FastAPI)
python -m scripts.chat_web --num-gpus 4    # Multi-GPU
```

### Testing
```bash
python -m pytest tests/ -v                 # Run all tests
python -m pytest tests/ -v -m "not slow"   # Skip slow tests
```

### Evaluation
```bash
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval
python -m nanochat.report generate
```

## Project Structure

```
nanochat/
├── nanochat/          # Core library
│   ├── gpt.py         # GPT Transformer model
│   ├── engine.py      # Inference with KV cache
│   ├── tokenizer.py   # BPE tokenizer (GPT-4 style)
│   ├── dataloader.py  # Distributed data loading
│   ├── adamw.py       # Distributed AdamW optimizer
│   └── muon.py        # Muon optimizer
├── scripts/           # Training & inference scripts
│   ├── base_train.py  # Pretraining
│   ├── mid_train.py   # Midtraining
│   ├── chat_sft.py    # Supervised Fine-Tuning
│   ├── chat_rl.py     # Reinforcement Learning
│   └── chat_*.py      # Inference (cli, web, eval)
├── tasks/             # Evaluation tasks (ARC, GSM8K, MMLU, etc.)
├── runs/              # Training shell scripts
└── tests/             # Unit tests
```

## Training Pipeline Stages

1. **BASE (Pretraining)**: Causal LM on ~54B chars, d20 model = 561M params
2. **Midtraining**: Conversation tokens, identity/personality data
3. **SFT**: Fine-tuning on task mixtures (ARC, GSM8K, SmolTalk)
4. **RL**: Optional reinforcement learning stage

## Key Architecture Details

- **Rotary embeddings** (no learnable positional embeddings)
- **RMSNorm** without learnable parameters
- **ReLU² activation** in MLP
- **Group-Query Attention (GQA)** for efficient inference
- **Flash Attention 3** on Hopper+ GPUs (fallback to PyTorch SDPA)
- **Sliding window attention** patterns ("L" = full, "S" = half context)

## Code Conventions

- **Distributed printing**: Use `print0()` to print only from rank 0
- **Device detection**: Auto-detects CUDA/CPU/MPS
- **Configs**: Use `@dataclass` for configuration classes
- **Compiled kernels**: `@torch.compile()` for fused operations
- **Naming**: snake_case for functions/variables, CamelCase for classes
- **Philosophy**: Minimal dependencies, readable code, avoid over-abstraction

## Testing Notes

- Tests use pytest with `slow` marker for long-running tests
- Engine tests cover KV cache, token generation, reproducibility
- Run `python -m pytest tests/ -v -s` for verbose output

## Environment

- **Python**: 3.10+
- **Package Manager**: uv
- **Key deps**: PyTorch 2.9+, FastAPI, Hugging Face (datasets, tokenizers, transformers)
- **GPU**: Designed for 8xH100, supports single GPU and CPU
