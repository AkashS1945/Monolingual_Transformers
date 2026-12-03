# Hyperparameter Search for Nepali 500M-Token Transformer

## 1. Objective

Before committing to the full 500M-token (61,036-step) training run, we performed a
data-driven hyperparameter search to find the optimal `lr`, `warmup_fraction`,
`dropout`, `weight_decay`, and `grad_clip` for Nepali.

The goal was to simply avoid the common mistake of using default or intuition-based hyperparameters
from English-centric papers on a morphologically rich, low-resource
language like Nepali, where optimal settings can differ significantly.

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

### 3.2 Nepali — `ne-config-train.ipynb`

#### Stage 1: Learning Rate Screening

| LR | Val CE | Train-Val Gap | Holistic Score |
|---|---|---|---|
| **0.0003** | **7.9492** | **0.0574** | **7.9779** ✅ LR-A |
| 0.0007 | 7.9657 | 0.2643 | 8.0979 ✅ LR-B |
| 0.0010 | 8.0181 | 0.3637 | 8.1999 |
| 0.0001 | 8.2029 | -0.0111 | 8.2029 |
| 0.0030 | 8.1808 | 0.5245 | 8.4431 |
| 0.00005 | 8.4924 | -0.0016 | 8.4924 |

**Winners:** LR-A = `0.0003`, LR-B = `0.0007`

> **Key difference from Hindi:** The Nepali dataset had much larger gaps between training and validation loss at higher learning rates. This suggests the Nepali training data is noisier. The holistic score caught this and correctly picked `0.0003` as the most stable learning rate for Stage 1.

---

#### Stage 2: Warmup Fraction Screening (LR-A = 0.0003)

| Warmup Fraction | Avg Val CE |
|---|---|
| **0.02** | **7.9587** ✅ Winner |
| 0.20 | 7.9871 |
| 0.10 | 8.0046 |

**Winner:** `warmup_fraction = 0.02`

Because we picked a lower learning rate (`0.0003`), the model only needed a minimal **2% warmup**. The model takes very small steps at the start, so there is no risk of unstable jumps. Using a longer warmup (10%–20%) just wasted time.

---

#### Stage 3: Regularisation Screening

| Dropout | Weight Decay | Avg Val CE |
|---|---|---|
| **0.0** | **0.0** | **7.9043** ✅ Winner |
| 0.0 | 0.1 | 7.9272 |
| 0.1 | 0.1 | 7.9653 |
| 0.1 | 0.0 | 7.9695 |

**Winner:** `dropout = 0.0`, `weight_decay = 0.0`

Both Dropout and Weight Decay were turned off (set to **0.0**). This is because we are using the compute-optimal **Chinchilla regime**, where the model only sees each word once. Since it cannot memorize data it only sees once, adding regularisation just hurts the model's ability to learn. (See Section 4 for details).

---

#### Stage 4: Gradient Clipping

```
Stage 1 LR-A grad norms — peak: 0.761,  p95: 0.677
p95 norm < 1.0 — model is well-conditioned. Using clip=1.0 (no experiments needed).
```

**Winner:** `grad_clip = 1.0` (skipped — no experiments needed)

Because we used a low learning rate (`0.0003`), the gradient updates never spiked above `1.0`. The model was already training smoothly, so we didn't need to run clipping experiments. We kept the default `clip=1.0`.

---

#### Stage 5: 25M-Token Confirmation Run

| Config | LR | Avg Val CE (25M) |
|---|---|---|
| **Config-B** | **0.0007** | **7.3517** ✅ Winner |
| Config-A | 0.0003 | 7.5332 |

**Phase-2 Winner: Config-B**

> **Important note:** In this long 25M-token test, Config-B (`lr=0.0007`) actually beat Config-A (`lr=0.0003`). This happened because Stages 2–4 were tuned specifically for Config-A. However, when we ran them for a long time, the higher learning rate (`0.0007`) proved to be much faster and better. **The final optimal learning rate for Nepali is therefore `0.0007`**, which exactly matches Hindi.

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

### Nepali Model

```python
CFG = {
    "lr":              0.0007,
    "warmup_steps":    1220,     # = 61036 * 0.02 (2% warmup)
    "dropout":         0.0,
    "weight_decay":    0.0,
    "grad_clip":       1.0,
}
```

| Parameter | Value | Key Reason |
|---|---|---|
| `lr` | `0.0007` | Config-B won Stage 6 despite being ranked 2nd in Stage 1 |
| `warmup_fraction` | `0.02` | Tuned for LR-A (0.0003); at low LR, minimal warmup suffices |
| `dropout` | `0.0` | Chinchilla regime — no overfitting risk |
| `weight_decay` | `0.0` | Chinchilla regime — weights not yet large |
| `grad_clip` | `1.0` | p95 norm was 0.677 < 1.0; model well-conditioned, default retained |

---

## 6. Comparison: Hindi vs. Nepali

| Property | Hindi | Nepali |
|---|---|---|
| Stage 1 LR-A Winner | `0.0007` | `0.0003` |
| Warmup Winner | `10%` | `2%` |
| Regularisation | None | None |
| Stage 4 Gradient Clip | `0.5` | `1.0` |
| Stage 5 Final Winner | Config-A (`lr=0.0007`) | Config-B (`lr=0.0007`) |
| Final Val CE (25M tokens) | **7.1607** | **7.3517** |

**Observations:**
- The Hindi model was stable at `0.0007` right from the start. The Nepali model had more chaotic updates early on, so it initially preferred a lower `0.0003` learning rate.
- However, when given a longer test (Stage 5), both models ended up performing best with `0.0007`. The higher learning rate just needed more time to show its advantage.
- The Hindi model reached a better (lower) validation score than Nepali (`7.1607` vs `7.3517`), likely because the Hindi dataset is larger and more consistent.
- The Nepali model had very smooth gradient updates (no spikes above 1.0), meaning the Nepali text data might be cleaner or less noisy than the Hindi data.


