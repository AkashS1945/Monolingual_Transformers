# Phase 2 Design Decisions

This document has the architectural and pipeline design decisions made for Phase 2: Model Implementation, Pretraining, and Evaluation.

## Decision 1: Decoupling Tokenizer Training Data from LM Pretraining Data

### The Problem
In Phase 1, we collected ~800M tokens for both Hindi and Nepali. However, Phase 2 requires us to train the language model on ~500M tokens. Should the tokenizer and the language model use the exact same data size?

### The Decision
**We will train our tokenizers on the full 800M tokens, but sub-sample our dataset to ~500M tokens for language model pretraining.**

### Justification & Literature
Training the tokenizer on a larger dataset is standard practice. It helps the tokenizer learn a better vocabulary and reduces Out-Of-Vocabulary (OOV) issues. 

By sub-sampling the pretraining data to 500M tokens, we:
1. Follow the assignment's data limits.
2. Align our 25M parameter model with the optimal Chinchilla scaling laws ($20 \text{ tokens} \times 25\text{M parameters} = 500\text{M tokens}$). 
3. **Ensure Zero Domain Shift:** The 500M pretraining tokens are a strict subset of the 800M tokenizer tokens, guaranteeing equal data distribution.

**Proof from Literature:**
1. **GPT-3 (Brown et al., 2020)**: Reused the GPT-2 tokenizer (trained on 40GB WebText) for a completely different 300 Billion token corpus.
    
    ![GPT-3 Tokenizer Snippet](./Data_Subsampling/images/gpt3_highlight.png)

2. **RoBERTa (Liu et al., 2019)**: Used the GPT-2 tokenizer on 160GB of entirely different data.
    
    ![RoBERTa Tokenizer Snippet](./Data_Subsampling/images/roberta_highlight.png)

---

## Decision 2: Data Subsampling Strategy (Chinchilla 20:1)

### The Problem
Our cleaned corpora are too large (Hindi: 859M tokens, Nepali: 917M tokens). Training a 25M parameter model on this much data wastes compute time for diminishing returns.

### The Decision
**Sub-sample both training sets to exactly ~500M tokens, keeping around a 20% manual token ratio.** The original data files are left untouched.

| | Hindi | Nepali |
|---|---|---|
| **Manual words to keep** | **74.7M** (from 116.2M available) | **71.1M** (all available) |
| **Public words to keep** | **299.0M** (from 539.2M available) | **296.3M** (from 616.7M available) |
| **Manual tokens in subset** | **100M** (74.7M × 1.338) | **96.8M** (71.1M × 1.361) |
| **Total tokens** | **~500M ✅** | **~500M ✅** |
| **Final manual token %** | **✅ 20.0%** | **✅ ~19.4%** |

Both models meet the **"at least ~20% manual tokens"** requirement. We used all available manual data for Nepali (19.4%). Val and test splits are kept full for accurate evaluation.

### Justification
The Chinchilla scaling law (Hoffmann et al., 2022) states the optimal training token count is approximately **20 × Parameters**:
- For 25M parameters: optimal = 20 × 25M = **500M tokens**.

---

## Decision 3: Positional Embedding — Learned Absolute PE

### The Decision
**We use Learned Absolute Positional Embeddings (`nn.Embedding(max_seq_len, d_model)`).**

### Justification
1. **Sequence Length Constraint:** Learned Absolute PE inherently constraints the model to a hard `max_seq_len` (in our case, `512`), because there is no embedding to look up for any position beyond that. This directly answers the project's requirement on how positional embeddings constrain sequence length.
2. **Phase 3 Requirements:** Phase 3 logical tasks will require a sequence length of at most ~200 tokens. Therefore, our hard limit of `512` is more than enough to cover the reasoning chains without wasting memory.
3. **Efficiency:** I also chose it because of its simplicity and fast computation. A simple lookup table is extremely fast, highly stable to train, and avoids the complicated math required by other methods.

---

## Decision 4: Architecture — d=384, L=12, h=6

### Parameter Budget & Depth/Width Trade-off
When constrained to ~25M parameters, a classic **depth vs. width** trade-off arises.

| Component | **Our Config** (d=384, L=12, h=6) |
|---|---|
| Embedding (`V × d`) | 3.84M
| Per Block (MHA + FFN + LN) | 1.77M
| All Blocks Total | 21.25M (12 blocks)
| **Total WITH weight tying** | **~25M**

**Why Depth (L=12):**
1. **Parameter Efficiency:** `d=384, L=12` hits the 25M parameter target almost exactly (25.09M)
2. **Phase 3 Reasoning:** Phase 3 requires models to solve multi-hop logical reasoning chains (e.g., `A > B, B > C → A > C`). Each Transformer layer acts as a single "reasoning step." By choosing a deeper model (12 layers instead of 6), the model gains more sequential computation steps per token.

**The Decision:**
**Use d=384, L=12, h=6, FFN=1536 with weight tying to achieve exactly 25.09M parameters and maximize reasoning depth.**
