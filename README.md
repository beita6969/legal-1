# Legal-AFlow: GRPO Training for Legal AI Workflows

A framework for training large language models to generate legal reasoning workflows using Group Relative Policy Optimization (GRPO) with LoRA fine-tuning.

## Overview

This project implements an end-to-end pipeline for:
- Training LLMs (Qwen2.5/3) to generate legal reasoning workflows
- Using 6 specialized legal operators: `DirectAnswer`, `CaseLearning`, `StatuteLearning`, `Debate`, `LegalEnsemble`, `LegalRevise`
- GRPO-based reinforcement learning with multi-dimensional reward computation
- vLLM-accelerated inference for efficient training

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    GRPO Training Loop                        │
├─────────────────────────────────────────────────────────────┤
│  1. Workflow Generator (vLLM) → Generate workflow code       │
│  2. AFlow Executor (gpt-4o-mini) → Execute workflows         │
│  3. Reward Computer → Multi-dimensional evaluation           │
│  4. GRPO Trainer → Policy gradient update with LoRA          │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt

# Copy and configure API keys
cp config/aflow_llm.yaml.example config/aflow_llm.yaml
```

### Training

```bash
# Legal workflow training with Qwen2.5-7B
CUDA_VISIBLE_DEVICES=0 python train.py --config config/training_legal.yaml
```

## Project Structure

```
├── train.py                 # Main training entry point
├── src/
│   ├── grpo_trainer.py      # GRPO algorithm implementation
│   ├── rl_workflow_generator.py  # RL-driven workflow generation
│   ├── reward_computer.py   # Multi-dimensional reward computation
│   ├── prompt_optimizer.py  # Dynamic prompt optimization
│   ├── aflow_executor.py    # Workflow execution engine
│   └── legal/
│       ├── operators.py     # 6 legal operators
│       ├── retriever.py     # Legal case retrieval
│       └── data_processor.py # Legal data processing
├── config/
│   ├── training_legal.yaml  # Legal training configuration
│   └── datasets.yaml        # Dataset paths
└── data/legal/
    ├── cail2018/            # CAIL2018 dataset
    └── cn/                  # Chinese criminal law
```

## Legal Operators

| Operator | Description |
|----------|-------------|
| `DirectAnswer` | Direct legal question answering |
| `CaseLearning` | Learn from similar cases |
| `StatuteLearning` | Learn from relevant statutes |
| `Debate` | Multi-perspective legal debate |
| `LegalEnsemble` | Ensemble multiple legal opinions |
| `LegalRevise` | Revise based on feedback |

## Configuration

### Training Config (`config/training_legal.yaml`)

```yaml
model:
  name: Qwen/Qwen2.5-7B-Instruct
  use_lora: true
  lora_r: 64

training:
  batch_size: 4
  group_size: 4
  learning_rate: 5e-5
  total_steps: 300

reward:
  correctness_weight: 0.5
  efficiency_weight: 0.2
  diversity_weight: 0.15
  syntax_weight: 0.15
```

## Requirements

- Python 3.10+
- CUDA 11.8+
- 24GB+ GPU Memory (for Qwen2.5-7B)

## License

MIT License

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{legal-aflow-2024,
  title={Legal-AFlow: GRPO Training for Legal AI Workflows},
  year={2024}
}
```
