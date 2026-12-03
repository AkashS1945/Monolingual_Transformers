# Phase 2: Plan
## Model Implementation, Pretraining, and Evaluation

> **Languages:** Hindi (Model H) · Nepali (Model L)

---

## 1. Architecture Decision: d=384

### Verified Parameter Budget

| Component | d=384, L=12, h=6 (**Our Plan**) |
|---|---|
| Embedding (`V × d`) | 3.840M | 
| Per Block (MHA + FFN + LN) | 1.771M | 
| All Blocks (`L × block`) | 21.252M | 
| **Total WITH weight tying** | **25.09M** | 

**Conclusion:** `d=384, L=12` plan is a valid option for 25 million parameters.

For Phase 3 (comparative reasoning chains of 100–150 tokens), **depth beats width** — 12 layers give 12 sequential reasoning steps per token, critical for transitive inequality chaining.

---

## 2. Final Architecture Configuration

| Hyperparameter | Value | Justification |
|---|---|---|
| Vocabulary Size (`V`) | **10,000** (both) | Metaspace BPE: Fertility (Hindi 1.930, Nepali 1.493), UNK Rate (Hindi 1.52%, Nepali 1.08%) |
| Hidden Dimension (`d`) | **384** | Enables dk=64 per head (h=6)|
| Layers (`L`) | **12** | Maximizes depth for future Phases reasoning |
| Attention Heads (`h`) | **6** | dk = 384/6 = 64 — head dimension |
| FFN Dimension | **1,536** (4×d) | Standard 4× expansion factor for dense feature representation |
| Context Length | **512 tokens** | Covers Phase 3 reasoning sequences (100–150 tokens) with margin |
| Weight Tying | **Enabled** | Saves 3.84M params; shared input embedding ↔ LM head. |
| **Total Parameters** | **≈ 25.09M** | 3.840M (embed) + 21.252M (12 blocks) + ~0.001M (final LN) |
| Activation | **GELU** | Smoother gradient flow than ReLU |
| Normalization | **Pre-LayerNorm** | More stable for deep 12-layer stacks |
| Dropout | **0.0** | No overfitting |
| Positional Embedding | **Learned Absolute** |

---

## 3. Data Subsampling Strategy

### Target: ~500M tokens per model (Chinchilla 20:1 for 25M params)

| Language | Train Words | Fertility | Total Tokens | Words Needed | Fraction to Keep |
|---|---|---|---|---|---|
| Hindi | 642.2M | 1.930 | **1,239.4M**| **259.0M** | **40.3%** |
| Nepali | 674.1M | 1.493 | **1,006.4M**| **334.8M** | **49.6%** |

**Method:** Deterministic document-level subsampling with `seed=42`. Documents are iterated in fixed order; word counts accumulate until threshold is reached. **Preserves source distribution**.


---

## 4. Training Configuration (Kaggle GPU)

### Hardware & Memory

| Setting | Value | Reasoning |
|---|---|---|
| GPU | T4×2 (preferred) | 16GB × 2 = 32GB; DataParallel across 2 GPUs |
| Micro-Batch Size | **16** | 16 × 512 sequence length|
| Gradient Accumulation | **8** | Effective batch = 128; stable AdamW updates |
| Mixed Precision | **fp16 (AMP)** | Halves VRAM, ~2× throughput |

### Optimizer & Scheduler

| Setting | Value | Reasoning |
|---|---|---|
| Optimizer | **AdamW** | Standard for LM pretraining |
| Learning Rate | **0.0007** | Derived from Hyperparameter Search |
| Weight Decay | **0.0** | Derived from Hyperparameter Search |
| β₁, β₂ | **0.9, 0.95** | Standard GPT-3 values |
| Gradient Clip | **0.5 (Hindi), 1.0 (Nepali)** | Based on peak gradient norms from Hyperparameter Search |
| Scheduler | **Cosine Decay with Warmup** | Decays to 10% of peak LR |
| Warmup Steps | **6104 (Hindi), 1220 (Nepali)** | 10% for Hindi, 10% for Nepali |

### Checkpoint Strategy (Every 2000 Microsteps)

Each checkpoint saves a **single resume-capable dictionary**:

- **Retention:** Keep latest 3 + `best_checkpoint.pt` (by val loss) → prevents out of disk space

### Validation (Every 2000 Microsteps)
- Compute val cross-entropy on validation chunks
- log all values for the loss curve
- save `best_checkpoint_valLoss.pt`

### Throughput Estimate
```
Tokens/microstep:       8,192    (batch=16 × seq=512)
Total Microsteps:       61,036   (500M tokens)
Total Optimizer Steps:  7,630    (effective batch = 128)
```

---

## 5. Notebook Breakdown

### Repository Layout (Phase 2 additions to existing structure)

```text
Training/
  Bonus/                         ← Ablation models (without positional embeddings)
  Hindi/
    Hindi_Initial_Run/           ← Original run
    Hindi_Final/                 ← Final optimal run (4.33 CE, 76.19 PPL)
    Hindi_Optimal_Config/        ← Optimal config
  Nepal/
    Nepali_Final/                ← Final optimal run (4.36 CE, 78.51 PPL)
    Nepali_Optimal_Config/       ← Optimal config
```

### Notebook 1: `{lang}_subsample.ipynb`
- Stream `train.jsonl.gz`, accumulate word count doc-by-doc
- Stop once word threshold is hit (deterministic, seed=42)
- Write `data/{lang}/train_500m/train.jsonl.gz`
- Print source-level word count breakdown to verify distribution preserved

### Notebook 2: `{lang}_find_optimal_config.ipynb`
- Sweeps through Learning Rates, Warmup fractions, and Gradient Clipping.
- Produces the optimal `config.json`.

### Notebook 3: `{lang}_train_500m.ipynb`
**Architecture Implementation:**
- `MultiHeadCausalAttention`: Computes self-attention with an upper-triangular causal mask.
- `TransformerBlock`: Combines the Attention module with Pre-LayerNorms, a 1536-dim FeedForward network, and residual connections.
- `Model`: Contains vocabulary/positional embeddings, 12 `TransformerBlock`s, and the final `lm_head` projection.
- Causal mask verification and exact parameter counting.
- Distributed DataParallel and AMP (fp16) training loop.
- Dynamic loss logging and checkpoint saving.
**Evaluation:**
- Evaluates Intrinsic Metrics (CE, PPL, BPB)
- Generates 36 causal attention heatmaps and annotated graphs.
- Calculates translation metrics (BLEU-4, chrF++, ROUGE-L).
- Bundles all logs, plots, and weights into output zip files.
