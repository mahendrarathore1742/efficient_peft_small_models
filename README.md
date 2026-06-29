# SqlGPT — Efficient PEFT Trade-offs for Small Text-to-SQL Models

> **Key insight:** You don't need a large model. A 60M-parameter model with the right LoRA configuration recovers 84% of full fine-tuning accuracy while training less than 1% of parameters.

This repository contains the code and results for the paper:

**"How Small Can You Go? A Controlled Study of LoRA Rank, Target Module, and Quantization Trade-offs for Text-to-SQL on a 60M-Parameter Model"**

*Mahendra Singh Rathor — Independent Researcher*

📄 [arXiv Paper](#) *(link after publication)*

---

## What this paper is about

Most PEFT research studies billion-parameter models. This paper asks a different question: **on a small, fully reproducible 60M-parameter model, how much accuracy does each efficiency knob actually cost?**

We run a controlled, single-variable ablation study over:
- **LoRA rank** — r ∈ {2, 4, 8, 16, 32}
- **Adapted modules** — {q,v}, {q,k,v,o}, {q,v} + FFN
- **Precision** — FP16 baseline

Every configuration is evaluated on both task accuracy (exact-match, execution accuracy) and system metrics (trainable parameters, peak memory, training time).

---

## Key Results

| Config | Exact-Match | Exec. Acc | Trainable Params | Peak Mem (GB) |
|---|---|---|---|---|
| Zero-shot | 0.0% | 0.0% | 0 | — |
| Full fine-tuning | **71.2%** | **84.0%** | 60,506,624 | 2.31 |
| LoRA r=2 | 38.6% | 56.0% | 73,728 | 1.59 |
| LoRA r=4 | 45.8% | 64.0% | 147,456 | 1.59 |
| LoRA r=8 | 53.4% | 72.0% | 344,064 | 1.59 |
| LoRA r=16 ⭐ | 59.6% | 80.0% | 589,824 | 1.60 |
| LoRA r=32 | 60.4% | 80.0% | 1,179,648 | 1.61 |
| LoRA {q,k,v,o} | 59.2% | 76.0% | 589,824 | 1.69 |
| LoRA {q,v}+FFN | 58.6% | 80.0% | 786,432 | 1.74 |

⭐ **Sweet spot: LoRA r=16 on {q,v}** — 84% of full fine-tuning accuracy, 0.97% of parameters, 31% less memory.

### Pareto Plot

![Pareto Efficiency](pareto.png)

---

## Main Findings

1. **Rank saturation is early and abrupt** — accuracy improves steadily from r=2 to r=16, then plateaus. r=32 gains only 0.8 points over r=16 despite doubling the parameters.
2. **Rank is a better lever than module expansion** — adding more modules (keys, output projections, FFN) yields fewer accuracy points per parameter than simply increasing rank.
3. **Adapter memory is negligible at this scale** — peak memory varies by less than 0.02 GB across all LoRA rank configurations. Memory is dominated by frozen base weights, not adapters.

---

## Setup & Reproduce

### Requirements
```
transformers>=4.44.0
peft>=0.11
datasets
accelerate
sentencepiece
torch
```

### Run on Kaggle (recommended)
1. Go to [kaggle.com](https://kaggle.com) → New Notebook
2. Upload `sqlgpt_paper_experiments.ipynb`
3. Settings → Accelerator → **GPU T4 x2**
4. Run All — completes in ~35 minutes

### Run locally
```bash
pip install transformers>=4.44.0 peft>=0.11 datasets accelerate sentencepiece
jupyter notebook sqlgpt_paper_experiments.ipynb
```

> Note: A GPU is required for quantization configs (QLoRA INT8/NF4). CPU-only runs will skip quantization automatically.

---

## Repository Structure

```
├── sqlgpt_paper_experiments.ipynb   # Full experiment notebook
├── sqlgpt_final.tex                 # Paper source (LaTeX)
├── pareto.png                       # Pareto efficiency plots
├── results.csv                      # All experiment results
└── README.md
```

---

## Citation

If you use this code or findings, please cite:

```bibtex
@article{rathor2025sqlgpt,
  title={How Small Can You Go? A Controlled Study of LoRA Rank, Target Module,
         and Quantization Trade-offs for Text-to-SQL on a 60M-Parameter Model},
  author={Rathor, Mahendra Singh},
  journal={arXiv preprint},
  year={2025}
}
```

---

## Author

**Mahendra Singh Rathor**
mahendrarathore1743@gmail.com
