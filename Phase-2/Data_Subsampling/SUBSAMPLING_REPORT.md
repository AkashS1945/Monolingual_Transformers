# Phase-2 Data Preparation: 500M Token Subsampling

---

## 1. Objective

For Phase 2, the objective was to create a training dataset of **exactly 500 million tokens** for both Hindi and Nepali, pulling from our much larger raw text files.

As we are training the models using a "Chinchilla-optimal" single-epoch method, it means the model only looks at the data one time. Because of this, the quality, makeup, and exact size of the 500M token sample are important for the model's final performance.

---

## 2. Methodology & Constraints

We built a data pipeline that uses a two-pass streaming method. It follows three strict rules:

### A. Exact 500M Token Sizing via Fertility Translation
Running a BPE tokenizer over gigabytes of text just to count tokens is too slow. Instead, we use the **Token Fertility Rate** (which we calculated in Phase 1) to convert our 500M token goal into a word goal:
*   *Hindi Fertility (10k vocab):* `1.338 tokens/word` → Target: `~373.6M words`
*   *Nepali Fertility (10k vocab):* `1.28 tokens/word` → Target: `~390.6M words`
This lets us quickly count words by splitting text at spaces to estimate the correct file sizes.

### B. 20% High-Quality (Manual) Constraint
To make sure our we adhere the constraint of the project
*   **Target Manual Tokens:** At least `20%` (100M tokens) must come from `manual` scraped data.
*   **Target Public Tokens:** No more than `80%` (400M tokens) can come from `public` web crawls.

### C. Uniform Source Distribution
We didn't want one giant sources to take up all the space in the dataset. So we created a `compute_uniform_targets` algorithm:
1.  Give every source an equal share of the target.
2.  If a small source doesn't have enough words to fill its share, we take 100% of its words.
3.  We take the leftover space that the small source didn't use and share it equally among the bigger sources.
4.  We figure out a specific `keep_fraction` (a percentage to keep) for each source.

This ensures our final dataset is as diverse as possible.

---

## 3. Implementation: Two-Pass Streaming

Because our text files are too large to fit in standard computer memory, our scripts read the data in streams across two passes:

1.  **Pass 1 (Counting):** We stream through the entire raw `.jsonl.gz` file to count exactly how many words exist for each `source`. We also tag if they are `manual` or `public`.
2.  **Math Step:** We run our uniform distribution algorithm to find the exact `keep_fraction` needed for each source to hit our 100M and 400M token goals.
3.  **Pass 2 (Extraction):** We stream through the file a second time. When looking at a document, the script checks the source's `keep_fraction` and randomly decides to keep it or skip it based on that percentage. If chosen, the document is saved to the final file. This process stops the exact moment we hit our word targets.

---

Both of these files strictly meet the 500M token target and the 20% manual quality rule, making them the perfect starting point for our Phase-2 Transformer models.
