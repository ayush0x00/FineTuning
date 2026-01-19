# GPT-2 Fine-tuning Tutorial: Full, LoRA, and Adapter Methods

Complete implementation of GPT-2 fine-tuning for question answering using three approaches, all from scratch using only PyTorch (no external training libraries).

## Three Fine-tuning Methods

### 1. Full Fine-tuning (Baseline)
- **Updates:** All 124M parameters
- **Trainable:** 100% of parameters
- **Pros:** Best performance, simple to implement
- **Cons:** High memory usage, slow training, large checkpoints (~500MB)

### 2. LoRA (Low-Rank Adaptation)
- **Updates:** Low-rank matrices injected into attention layers
- **Trainable:** ~0.5-1% of parameters
- **How it works:** W_new = W_frozen + B·A (where B: d×r, A: r×d, r=4-8)
- **Pros:** Very parameter efficient, fast training, small checkpoints (~5MB)
- **Cons:** Slightly lower performance than full fine-tuning

### 3. Adapters (Bottleneck Modules)
- **Updates:** Small modules inserted between transformer layers
- **Trainable:** ~2-3% of parameters
- **How it works:** Down-project → Non-linearity → Up-project → Residual
- **Pros:** Modular, parameter efficient, decent performance
- **Cons:** Adds inference latency (extra layers)

## Project Structure

```
FineTuneDeploy/
├── data/
│   ├── train_qa_extended.json     # 70 training examples
│   ├── val_qa_extended.json       # 15 validation examples
│   ├── test_qa_extended.json      # 5 test examples
├── models/
│   ├── gpt2_model.py              # GPT-2 wrapper
│   ├── lora.py                    # LoRA implementation (TODO)
│   └── adapter.py                 # Adapter implementation (TODO)
├── training/
│   ├── full_finetune.py           # Full fine-tuning trainer
│   ├── lora_finetune.py           # LoRA trainer (TODO)
│   └── adapter_finetune.py        # Adapter trainer (TODO)
├── utils/
│   ├── dataset.py                 # PyTorch Dataset
│   └── evaluation.py              # Evaluation utilities
├── scripts/
│   └── 01_full_finetune.py        # Full fine-tuning script
└── checkpoints/                   # Saved models
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Prepare dataset (if not already done)
python data/prepare_data.py
```

## Usage

### Full Fine-tuning
```bash
python scripts/01_full_finetune.py
```

### LoRA Fine-tuning (Coming Soon)
```bash
python scripts/02_lora_finetune.py
```

### Adapter Fine-tuning (Coming Soon)
```bash
python scripts/03_adapter_finetune.py
```

## Implementation Plan

### ✅ Completed
- [x] Project structure
- [x] Data preparation (90 QA pairs)
- [x] GPT-2 model wrapper with MPS support
- [x] Custom PyTorch Dataset
- [x] Full fine-tuning trainer
- [x] Evaluation utilities
- [x] Full fine-tuning script

### 🚧 In Progress
- [ ] LoRA implementation from scratch
  - [ ] Low-rank matrix injection
  - [ ] Parameter freezing logic
  - [ ] LoRA-specific trainer
- [ ] Adapter implementation from scratch
  - [ ] Bottleneck module design
  - [ ] Adapter insertion logic
  - [ ] Adapter-specific trainer

### 📊 Future
- [ ] Comparison notebook
- [ ] Performance benchmarks (accuracy, speed, memory)
- [ ] Visualization of results
- [ ] Export for deployment

## Key Differences Explained

### LoRA vs Adapters

**LoRA (Parallel Path):**
```
Input → [Frozen W] → Output
              ↓
           [B·A]
```
- Modifies weight matrices themselves
- Can be merged into base weights after training
- No architectural changes

**Adapters (Sequential Path):**
```
Input → [Frozen Transformer] → [Adapter Module] → Output
```
- Adds new layers to the architecture
- Cannot be merged, always separate modules
- Slightly slower inference

## Requirements

- Python 3.8+
- PyTorch 2.0+ (with MPS support for Apple Silicon)
- Transformers (for model loading only)
- 8GB+ RAM recommended
- GPU/MPS recommended (CPU training is slow)

## Notes

- All training loops implemented from scratch (no HuggingFace Trainer)
- MPS backend used for Apple Silicon Macs
- Small dataset (90 examples) for quick demonstration
- For production, use larger datasets (1000+ examples)
