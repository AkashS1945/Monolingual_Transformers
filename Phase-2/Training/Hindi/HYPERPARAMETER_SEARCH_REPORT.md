# Hyperparameter Search for Hindi 500M-Token Transformer

## 1. Objective

Before committing to the full 500M-token (61,036-step) training run, we performed a
data-driven hyperparameter search to find the optimal `lr`, `warmup_fraction`,
`dropout`, `weight_decay`, and `grad_clip` for Hindi

The goal was to simply avoid the common mistake of using default or intuition-based hyperparameters
from English-centric papers on a morphologically rich, low-resource
language like Hindi, where optimal settings can differ significantly.

---

## 2. Methodology: Step-by-Step Elimination Search

We performed **Step-by-Step Elimination Search** fixing all parameters to a stable
baseline and optimizing each dimension at a time, in order of sensitivity:

```
LR → Warmup → Regularisation → Gradient Clipping → 25M Confirmation
```

### Budget

Each run was set to **1520 microsteps (~12.5M tokens)**.

> **Why 1520 steps (~12.5M tokens)?**
> 608 steps (1% of the total run) is too short to see a clear separation in the loss curves. We chose 1520 steps (2.5% of the total run) because it provides enough training time to clearly rank which hyperparameters are performing best, while still being very fast to compute.

### Ranking Criterion (Stage 1)

Rather than ranking by raw validation CE, we used a **holistic score** that penalizes
large train–validation gaps:

```
holistic_score = val_ce + 0.5 × max(0, val_ce − train_ce)
```

This deliberately prefers LRs that generalize stably over those that happen to achieve
a low val CE by overfitting the small window.

---

## 3. Stage-by-Stage Results

### 3.1 Hindi — `hi-optimal-config.ipynb`

#### Stage 1: Learning Rate Screening

| LR | Val CE | Train-Val Gap | Holistic Score |
|---|---|---|---|
| **0.0007** | **7.6708** | **0.1205** | **7.7311** ✅ LR-A |
| 0.0010 | 7.7046 | 0.1217 | 7.7654 ✅ LR-B |
| 0.0003 | 7.7282 | 0.0782 | 7.7673 |
| 0.0030 | 7.7894 | 0.0987 | 7.8387 |
| 0.0001 | 8.0560 | 0.1284 | 8.1202 |
| 0.00005 | 8.4157 | 0.0953 | 8.4633 |

**Winners:** LR-A = `0.0007`, LR-B = `0.001`

`lr=0.0007` achieved the best holistic score it was fast enough to learn quickly, but not so high that it caused unstable jumps in the loss. Smaller learning rates (`3e-4`, `1e-4`) learned too slowly for a 25M-parameter model, while `3e-3` was too chaotic and unstable.

---

#### Stage 2: Warmup Fraction Screening (LR-A = 0.0007)

| Warmup Fraction | Avg Val CE |
|---|---|
| **0.10** | **7.6309** ✅ Winner |
| 0.02 | 7.6348 |
| 0.20 | 7.7610 |

**Winner:** `warmup_fraction = 0.10`

A **10% warmup** worked best. Because we picked a higher learning rate (`0.0007`), the model needs a longer runway to speed up. If we only used a 2% warmup, the model would take huge, unstable steps too early in training. A 20% warmup was too slow and wasted training time.

---

#### Stage 3: Regularisation Screening

| Dropout | Weight Decay | Avg Val CE |
|---|---|---|
| **0.0** | **0.0** | **7.6012** ✅ Winner |
| 0.0 | 0.1 | 7.6655 |
| 0.1 | 0.1 | 7.6793 |
| 0.1 | 0.0 | 7.7312 |

**Winner:** `dropout = 0.0`, `weight_decay = 0.0`

Both Dropout and Weight Decay were turned off (set to **0.0**). This is because we are using the compute-optimal **Chinchilla regime**, where the model only sees each word once. Since it cannot memorize data it only sees once, adding regularisation just hurts the model's ability to learn. (See Section 4 for details).

---

#### Stage 4: Gradient Clipping

```
Stage 1 LR-A grad norms — peak: 1.378,  p95: 1.075
p95 norm = 1.075 > 1.0 — running clipping experiments.
```

| Grad Clip | Avg Val CE |
|---|---|
| **0.5** | **7.6045** ✅ Winner |
| 1.0 | 7.6532 |
| 2.0 | 7.6818 |

**Winner:** `grad_clip = 0.5`

During Stage 1, the gradients (learning steps) occasionally spiked too high (above `1.0`). By setting the gradient clip to **0.5**, we forced the updates to be smaller and smoother. This conservative approach prevented sudden errors and gave us the best validation score.

---

#### Stage 5: 25M-Token Confirmation Run

| Config | LR | Avg Val CE (25M) |
|---|---|---|
| **Config-A** | **0.0007** | **7.1607** ✅ Winner |
| Config-B | 0.0010 | 7.1884 |

**Phase-2 Winner: Config-A**

---

## 4. Why Both Models Chose Zero Regularisation

Both models chose `dropout = 0.0` and `weight_decay = 0.0`. This matches the guidelines from the famous **Chinchilla scaling paper**.

### The Chinchilla Argument

Our models have **25M parameters** and are trained on **500M tokens**. According to the Chinchilla rule (20 tokens per parameter), this means the model only gets to read the dataset **one time**.

Because of this:
- **No Overfitting:** The model cannot memorize the training data because it never sees the same sentence twice. There is nothing to "regularize" against.
- **Dropout hurts learning:** Dropout turns off random parts of the model to prevent memorization. But since we aren't memorizing anyway, it just blocks the model from learning properly on its one pass through the data.
- **Weight Decay hurts learning:** Weight Decay stops weights from getting too big over many repeated epochs. Since we only do 1 epoch, the weights don't have time to get too big.

> **In short:** Regularisation stops a model from memorizing. Since our model only reads the book once, it hasn't memorized anything yet. Adding regularisation here is like forcing a student to close their eyes for half the test!

---

## 5. Final Optimal Configurations

### Hindi Model

```python
CFG = {
    "lr":              0.0007,
    "warmup_steps":    6104,     # = 61036 * 0.10 (10% warmup)
    "dropout":         0.0,
    "weight_decay":    0.0,
    "grad_clip":       0.5,
}
```

| Parameter | Value | Key Reason |
|---|---|---|
| `lr` | `0.0007` | Best holistic score in Stage 1; stable and aggressive |
| `warmup_fraction` | `0.10` | High LR needs longer ramp-up to avoid early instability |
| `dropout` | `0.0` | Chinchilla regime — no overfitting risk |
| `weight_decay` | `0.0` | Chinchilla regime — weights not yet large |
| `grad_clip` | `0.5` | p95 norm was 1.075 > 1.0; tighter clip improved stability |

---

## 6. Comparison: Hindi vs. Nepali

| Property | Hindi | Nepali |
|---|---|---|
| Stage 1 LR-A Winner | `0.0007` | `0.0003` |
| Warmup Winner | `10%` | `2%` |
| Regularisation | None | None |
| Stage 4 Gradient Clip | `0.5`  | `1.0`  |
| Stage 5 Final Winner | Config-A (`lr=0.0007`) | Config-B (`lr=0.0007`) |
| Final Val CE (25M tokens) | **7.1607** | **7.3517** |

**Observations:**
- The Hindi model was stable at `0.0007` right from the start. The Nepali model had more chaotic updates early on, so it initially preferred a lower `0.0003` learning rate.
- However, when given a longer test (Stage 5), both models ended up performing best with `0.0007`. The higher learning rate just needed more time to show its advantage.
- The Hindi model reached a better (lower) validation score than Nepali (`7.1607` vs `7.3517`), likely because the Hindi dataset is larger and more consistent.
- The Nepali model had very smooth gradient updates (no spikes above 1.0), meaning the Nepali text data might be cleaner or less noisy than the Hindi data.
