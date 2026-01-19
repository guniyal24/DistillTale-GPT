# 🎯 GPT-2 Knowledge Distillation on TinyStories

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

*Distilling GPT-2 Large (774M params) into a compact 30M parameter student model*

[Overview](#-overview) • [Architecture](#️-architecture) • [Features](#-features) • [Results](#-results) • [Quick Start](#-quick-start) • [Training](#-training)

</div>

---

## 📋 Overview

This project implements **knowledge distillation** to compress GPT-2 Large (774M parameters) into a lightweight student model (30M parameters) - achieving a **96% reduction in model size** while maintaining strong language generation capabilities on the TinyStories dataset.

### 🎓 What is Knowledge Distillation?

Knowledge distillation transfers knowledge from a large "teacher" model to a smaller "student" model by training the student to mimic both:
- **Hard targets**: The actual next-token predictions (ground truth)
- **Soft targets**: The teacher's probability distributions (learned patterns)

This creates models that are:
- ✅ **25x smaller** in size
- ✅ **Retain high quality** language generation

---

## 🏗️ Architecture

### Student Model Specifications
```python
Model Configuration:
├── Layers: 6 transformer blocks
├── Attention Heads: 6 heads per layer
├── Embedding Dimension: 384
├── Vocabulary Size: 50,257 tokens
├── Context Length: 512 tokens
├── Total Parameters: 30.1M
└── Compression Ratio: 96% reduction from teacher
```

### Model Components

| Component | Description |
|-----------|-------------|
| **Token Embeddings** | 50,257 vocab × 384 dimensions |
| **Positional Embeddings** | Learned position encodings (512 max length) |
| **Transformer Blocks** | 6 layers with multi-head attention + FFN |
| **Layer Normalization** | Pre-norm architecture for stable training |
| **Causal Attention** | Masked self-attention for autoregressive generation |
| **Weight Tying** | Shared weights between embeddings and output layer |

---

## ✨ Features

### 🔬 Advanced Training Techniques

- **Knowledge Distillation Loss**
  - Hard loss: Cross-entropy with ground truth labels
  - Soft loss: KL divergence with teacher predictions
  - Configurable temperature (T=1.9) and alpha (α=0.94) hyperparameters

- **Mixed Precision Training**
  - Automatic Mixed Precision (AMP) for faster training
  - Gradient scaling to prevent underflow
  - ~2x speedup on modern GPUs

- **Gradient Accumulation**
  - Effective batch size: 32 (4 batches × 8 accumulation steps)
  - Enables large batch training on limited GPU memory

- **Learning Rate Scheduling**
  - Cosine annealing with linear warmup
  - Warmup: 1,000 iterations
  - Max LR: 8e-4 → Min LR: 8e-5

- **Gradient Clipping**
  - Max gradient norm: 1.0
  - Prevents exploding gradients during training

### 💾 Robust Checkpoint System

- Automatic best model saving based on validation loss
- Latest checkpoint saving every 5,000 iterations
- Resume training from checkpoints seamlessly
- Complete training state preservation (optimizer, scaler, metrics)

### 📊 Comprehensive Logging

- Training metrics logged every 100 iterations
- Validation evaluation every 1,000 iterations
- JSON training logs for analysis and visualization
- Real-time perplexity monitoring

---

## 📈 Results

### Training Performance

| Metric | Initial | Final | Improvement |
|--------|---------|-------|-------------|
| **Validation Loss** | 10.86 | 2.08 | **80.8% ↓** |
| **Validation Perplexity** | 50,954 | 8.18 | **99.98% ↓** |
| **Training Time** | - | ~5.3 hours | 20,000 iterations |

### Loss Progression
```
Iteration     Val Loss    Perplexity    Status
─────────────────────────────────────────────────
Initial       10.8601     50,954.27     🔴
1,000         4.0462      57.49         🟡
3,000         3.1397      23.96         🟡
5,000         2.7566      16.34         🟢
7,000         2.5467      13.22         🟢
10,000        2.3455      10.77         🟢
15,000        2.1489      8.82          🟢
19,000        2.0832      8.25          ✅
Final         2.0753      8.18          ✅
```

### Sample Generation

**Prompt:** "Once upon a time"

**Generated Story:**
> Once upon a time, there was a little boy named Timmy. Timmy loved to play outside in the sunshine. One day, Timmy saw a big, green bee flying in the sky. He wanted to play with the bee, but the bee was too high for Timmy to reach.
>
> Timmy asked his new friend, a little bird named Sally, for help. Sally was very happy and took a deep breath. She taught Timmy how to throw the bee in the air and be safe. Timmy was very happy and thanked Sally for being so kind to her friend.
>
> From that day on, Timmy and Sally became the best of friends and always played together in the garden. They always played and had fun together.

---

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
CUDA-capable GPU (recommended)
8GB+ GPU memory
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/gpt2-distillation.git
cd gpt2-distillation

# Install dependencies
pip install torch transformers datasets accelerate tokenizers tqdm matplotlib numpy
```

### Generate Text (Using Pre-trained Model)
```python
from distill_gpt import generate_text

# Generate a story
generate_text(
    prompt="Once upon a time",
    max_length=150,
    temperature=0.8,
    top_k=50
)
```

---

## 🎯 Training

### Configuration

All training hyperparameters are centralized in the `TrainConfig` dataclass:
```python
@dataclass
class TrainConfig:
    # Model Architecture
    n_layer: int = 6              # Transformer layers
    n_head: int = 6               # Attention heads
    n_embd: int = 384             # Embedding dimension
    block_size: int = 512         # Context length
    
    # Training
    batch_size: int = 4           # Per-device batch size
    grad_accum: int = 8           # Gradient accumulation steps
    max_iters: int = 20000        # Total training iterations
    
    # Optimizer
    lr: float = 8e-4              # Peak learning rate
    min_lr: float = 8e-5          # Minimum learning rate
    warmup_iters: int = 1000      # Warmup iterations
    weight_decay: float = 0.01    # L2 regularization
    
    # Distillation
    temperature: float = 1.9      # Softmax temperature
    alpha: float = 0.94           # Hard/soft loss balance
    
    # Data
    max_train_samples: int = 30000   # Training set size
    max_val_samples: int = 2000      # Validation set size
```

### Train from Scratch
```python
from distill_gpt import train

# Start training
train()
```

### Resume Training
```python
config = TrainConfig(resume_from_checkpoint=True)
train()
```

### Monitor Training
```bash
# Training logs are saved to ./outputs/training_log.json
# Checkpoints saved to ./outputs/

# View training progress
tail -f training.log  # If redirecting stdout
```

---

## 📊 Training Details

### Dataset

- **Source**: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) - synthetic short stories
- **Training samples**: 30,000 stories
- **Validation samples**: 2,000 stories
- **Preprocessing**: GPT-2 tokenization with padding/truncation to 512 tokens

### Loss Function

The distillation loss combines hard and soft targets:
```python
L_total = α × L_hard + (1 - α) × L_soft

where:
  L_hard = CrossEntropy(student_logits, ground_truth)
  L_soft = KL_Divergence(student_logits/T, teacher_logits/T) × T²
  α = 0.94 (favors ground truth)
  T = 1.9 (temperature for softening distributions)
```

## 📊 Evaluation Metrics

### Perplexity

Measures how well the model predicts the next token:
- **Lower is better**
- Final perplexity: **8.18**
- Indicates the model is ~8-way confused on average

### Loss Components

| Loss Type | Description | Final Value |
|-----------|-------------|-------------|
| **Total Loss** | Combined distillation loss | 2.08 |
| **Hard Loss** | Cross-entropy with labels | 2.10 |
| **Soft Loss** | KL divergence with teacher | 1.66 |

---

## 🎨 Generation Examples

### Creative Stories
```python
# Generate with different temperatures
generate_text(prompt="A brave knight", temperature=0.7)  # More focused
generate_text(prompt="A brave knight", temperature=1.0)  # More creative
```

### Controlled Generation
```python
# Use top-k sampling
generate_text(
    prompt="The magical forest",
    temperature=0.9,
    top_k=40,        # Sample from top 40 tokens only
    max_length=200
)
```

---

## 🔬 Key Insights

### Why Knowledge Distillation Works

1. **Teacher provides richer signal**: Soft targets contain more information than hard labels
2. **Dark knowledge**: Teacher's wrong predictions teach useful patterns
3. **Regularization effect**: Prevents overfitting to training data
4. **Efficient learning**: Student learns faster from teacher's experience

### Architectural Choices

- **6 layers**: Sweet spot for TinyStories complexity
- **384 dimensions**: Balances capacity and efficiency
- **Pre-norm architecture**: Better gradient flow than post-norm
- **Weight tying**: Reduces parameters without hurting performance

---

## 📚 References

### Papers

1. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) - Hinton et al., 2015
2. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) - GPT-3, Brown et al., 2020
3. [TinyStories: How Small Can Language Models Be](https://arxiv.org/abs/2305.07759) - Eldan & Li, 2023

### Resources

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)

---

</div>
