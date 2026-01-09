# CosineFactor: Cosine-Momentum AdaFactor

This repository contains a paper-driven optimizer project that combines ideas from **Adafactor** (memory-efficient second-moment estimation) and **decoupled weight decay (AdamW)**, with an implementation centered around a **cosine relative-step scheduler + momentum (β1)**.  
We benchmark the optimizer on a simple **MLP autoencoder** training run (~16,850 steps, 20 epochs) and track **convergence, stability, and runtime**.

---

## What’s inside

### 1) Notebook: implementation + experiments
The main notebook contains:
- **Optimizer implementation**
  - Adafactor-style **factored second moment** (row/column statistics for matrices)
  - **Momentum (β1)** on top of the adaptive update
  - **Cosine scheduling** for the relative step size / learning-rate behavior
  - Core hyperparameters exposed for easy tuning (β1/β2, epsilons, clipping threshold, weight decay)

- **Model + training loop**
  - A compact **MLP autoencoder** (Linear + ReLU encoder/decoder, Sigmoid output)
  - Training for **20 epochs** (≈ **16,850** total steps)

- **Evaluation and diagnostics**
  - Convergence curves (loss vs. steps/epochs)
  - Runtime measurements (per epoch and/or overall)
  - Stability signals (e.g., update/gradient norms, clipping activity — if enabled)

### 2) Slides: paper review + design rationale
The slide deck documents:
- **Theoretical foundations** from the two core papers (Adafactor & AdamW / decoupled weight decay)
- The key algorithmic choices behind **CosineFactor**
- A structured summary of experiments and the **memory ↔ convergence** tradeoffs
- “Insights & observations” bridging **paper settings** to **our setup**

---

## Repository structure
- `notebooks/MC_ADAFACTOR.ipynb` – main implementation + experiments
- `slides/CM_ADAFACTOR.pdf` – presentation (paper review + method + results)

---

## Quickstart

### 1) Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
