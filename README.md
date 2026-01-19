# GPT-2 Fine-tuning Tutorial

Complete implementation of GPT-2 fine-tuning for question answering using three approaches:
1. **Full Fine-tuning** - Update all model parameters
2. **LoRA** - Low-Rank Adaptation (PEFT)
3. **Adapters** - Bottleneck adapter modules (PEFT)

All implementations are from scratch using only PyTorch (no external training libraries).

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

```
FineTuneDeploy/
├── data/                  # Dataset preparation
├── models/                # Model implementations
├── training/              # Training scripts
├── utils/                 # Utilities
└── notebooks/             # Step-by-step tutorials
```

## Usage

Start with `notebooks/01_full_finetune.ipynb` for the baseline full fine-tuning approach.

