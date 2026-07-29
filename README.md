# How Small Can You Go? Efficient PEFT Trade-offs for Small Text-to-SQL Models

[![arXiv](https://img.shields.io/badge/arXiv-2607.25583-b31b1b.svg)](https://arxiv.org/abs/2607.25583)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

> **How Small Can You Go? A Controlled Study of LoRA Rank, Target Modules, and Quantization Trade-offs for Text-to-SQL on a 60M-Parameter Model**
>
> Mahendra Singh Rathor, Anagheem Azzam — arXiv:2607.25583

---

## Overview

This repository contains the full experiment code for our controlled ablation study of parameter-efficient fine-tuning (PEFT) on a 60M-parameter T5-small model for text-to-SQL on WikiSQL.

**The core question:** When adapting a small model on a budget — which LoRA settings actually matter and which are a waste?

**Key findings:**
- LoRA r=16 on {q,v} modules recovers **83.7% of full fine-tuning accuracy** using only **1% of trainable parameters** and **31% less peak memory**
- Rank beyond r=16 yields **no measurable accuracy gain**
- QLoRA NF4 achieves **53.2% accuracy at only 0.60 GB peak memory** — a 74% memory reduction vs full fine-tuning
- Results are **consistent across 3 random seeds**

---

## Results Summary

| Config | Exact-Match | Exec. Acc | Trainable Params | Peak Mem (GB) |
|--------|-------------|-----------|-----------------|---------------|
| Zero-shot | 0.0% | 0.0% | 0 | — |
| Full FT | 71.2% | 84.0% | 60.5M | 2.31 |
| LoRA r=2 | 38.6% | 56.0% | 73,728 | 1.59 |
| LoRA r=4 | 45.8% | 64.0% | 147,456 | 1.59 |
| LoRA r=8 | 53.4% | 72.0% | 344,064 | 1.59 |
| **LoRA r=16** | **59.6%** | **80.0%** | **589,824** | **1.60** |
| LoRA r=32 | 60.4% | 80.0% | 1,179,648 | 1.61 |
| LoRA {q,k,v,o} | 59.2% | 76.0% | 589,824 | 1.69 |
| LoRA {q,v}+FFN | 58.6% | 80.0% | 786,432 | 1.74 |
| QLoRA INT8 | 52.8% | 72.0% | 294,912 | 0.60 |
| QLoRA NF4 | 53.2% | 76.0% | 294,912 | 0.60 |

---

## Why This Matters

Companies using OpenAI/Claude APIs for internal SQL tools pay ongoing costs and send private data to external servers. This paper shows you can:

- Fine-tune a **free, open-source 60M model** on your own data
- Run it on a **single cheap GPU or CPU**
- Get **good accuracy** with minimal memory
- **One-time cost**, data stays private

---

## Repository Structure

```
efficient_peft_small_models/
│
├── efficient_peft_small_models.ipynb   # Full experiment notebook (run on Kaggle T4)
├── efficient_peft_small_models.tex     # LaTeX source of the paper
├── refs.bib                            # Bibliography
├── pareto.png                          # Pareto plot — seed 42
├── seed_2.png                          # Pareto plot — seed 123
├── seed_3.png                          # Pareto plot — seed 456
├── results/
│   ├── seed_1.csv                      # Full results — seed 42
│   ├── seed_2.csv                      # Full results — seed 123
│   └── seed_3.csv                      # Full results — seed 456
└── README.md
```

---

## Reproducing the Experiments

### On Kaggle (recommended — free T4 GPU)

1. Go to [kaggle.com](https://kaggle.com) and create a free account
2. Upload `efficient_peft_small_models.ipynb`
3. Settings → Accelerator → **GPU T4 x2**
4. Run All — completes in ~35 minutes per seed

### Requirements

```bash
pip install transformers>=4.44.0 peft>=0.11 datasets accelerate
pip install bitsandbytes==0.41.3 evaluate matplotlib pandas
```

### Run a single config

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import LoraConfig, get_peft_model, TaskType

model = AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small")
tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-small")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q", "v"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 589,824 || all params: 61,096,448 || trainable%: 0.9654
```

---

## Citation

If you use this work, please cite:

```bibtex
@article{rathor2025smallpeft,
  title={How Small Can You Go? A Controlled Study of LoRA Rank, Target Modules,
         and Quantization Trade-offs for Text-to-SQL on a 60M-Parameter Model},
  author={Rathor, Mahendra Singh and Azzam, Anagheem},
  journal={arXiv preprint arXiv:2607.25583},
  year={2025}
}
```

---

## Authors

**Mahendra Singh Rathor** — Independent Researcher, Jaipur, India
mahendrarathore1743@gmail.com

**Anagheem Azzam** — Independent Researcher, Hamburg, Germany
anagheem.azzam@gmail.com

---

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) —
you are free to use, share, and adapt with attribution.
