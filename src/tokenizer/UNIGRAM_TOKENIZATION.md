# Unigram Tokenizer Training & Methodology

---

## 1. What We Did
We trained custom **Unigram** tokenizers for both the Hindi and Nepali corpora. Similar to the BPE approach, the training was performed using a **streaming iterator** to handle the massive multi-gigabyte datasets without crashing the RAM.

We performed a **Grid Search** over the same three vocabulary sizes:
- 5,000 tokens
- 8,000 tokens
- 10,000 tokens

The models were evaluated on the held-out `val.jsonl.gz` datasets to measure **Fertility**, **Characters per Token**, and **Unknown (UNK) Rate**.

---

## 2. Pre-Tokenizer Data Cleaning

The Unigram tokenizer used the same character-level Regex filter as the BPE tokenizer to guarantee a pure Devanagari/English vocabulary:
```python
_NOISE = re.compile(r'[^\u0900-\u097F\x20-\x7E\s]')
```

---

## 3. Key Hyperparameters Explained

### `limit_alphabet = 1000`
Just like BPE, we capped the initial alphabet at exactly `1000`. Unigram starts with a massive vocabulary and prunes it down. Capping the initial alphabet prevents the model from retaining hundreds of rare, isolated junk characters in its final vocabulary.

### `unk_piece = "<unk>"`
Unigram handles unknown characters dynamically, but due to our strict regex filtering, the model never actually needs to use the `<unk>` token during evaluation.

---

## 4. Results (Unigram Grid Search)

### Hindi Unigram Results
*Data source: `hindi-unigram-training.ipynb`*

| Config | Vocab Size | Chars/Token | Fertility (Tokens/Word) | UNK % | Training Time |
|--------|------------|-------------|-------------------------|-------|---------------|
| Unigram-5000 | 5,000 | 3.335 | 1.526 | 0.000000% | ~107.7 mins |
| Unigram-8000 | 8,000 | 3.626 | 1.403 | 0.000000% | ~111.0 mins |
| **Unigram-10000** | **10,000** | **3.751** | **1.357** | **0.000000%** | **~108.2 mins** |

**Conclusion (Hindi):** `Unigram-10000` is the best Unigram configuration, achieving a fertility of 1.357. However, it is slightly worse than BPE-10000 (which achieved 1.338). Furthermore, Unigram took significantly longer to train (~1.8 hours vs ~12 minutes for BPE).

**Tokenization Examples:**
*(Note the `▁` character, which Unigram uses to represent spaces)*
```text
Sample: विषय-सूची /मौद्रिक नीति और मुद्रास्फीति/

Unigram-5000:  ['▁विषय', '-', 'सू', 'च', 'ी', '▁', '/', 'म', 'ौ', 'द्', 'रिक', '▁नीति', '▁और', '▁मुद्रा', 'स्', 'फी', 'ति']
Unigram-8000:  ['▁विषय', '-', 'सू', 'च', 'ी', '▁', '/', 'मौद्रिक', '▁नीति', '▁और', '▁मुद्रास्फीति', '/', '▁', '/', 'वै', 'श', '्विक']
Unigram-10000: ['▁विषय', '-', 'सू', 'च', 'ी', '▁', '/', 'मौद्रिक', '▁नीति', '▁और', '▁मुद्रास्फीति', '/', '▁', '/', 'वै', 'श', '्विक']
```

### Nepali Unigram Results
*Data source: `nepali-unigram-training.ipynb`*

| Config | Vocab Size | Chars/Token | Fertility (Tokens/Word) | UNK % | Training Time |
|--------|------------|-------------|-------------------------|-------|---------------|
| Unigram-5000 | 5,000 | 3.587 | 1.786 | 0.000000% | ~107.5 mins |
| Unigram-8000 | 8,000 | 3.941 | 1.625 | 0.000000% | ~104.8 mins |
| **Unigram-10000** | **10,000** | **4.098** | **1.563** | **0.000000%** | **~113.4 mins** |

**Conclusion (Nepali):** `Unigram-10000` performs the best among the Unigram models. However, it significantly underperforms BPE-10000 (fertility of 1.563 vs BPE's 1.417). 

**Tokenization Examples (Notice how the words merge at higher vocab sizes):**
```text
Sample: फेन्टा द कोका-कोला कम्पनीबाट निर्मित एक तरल पेय पदार्थ हो ।

Unigram-5000:  ['▁फ', 'ेन्ट', 'ा', '▁', 'द', '▁', 'को', 'का', '-', 'को', 'ला', '▁कम्पनी', 'बाट', '▁निर्', 'मित', '▁एक', '▁तर']
Unigram-8000:  ['▁फ', 'ेन्ट', 'ा', '▁', 'द', '▁', 'को', 'का', '-', 'को', 'ला', '▁कम्पनी', 'बाट', '▁निर्मित', '▁एक', '▁तर', 'ल']
Unigram-10000: ['▁फ', 'ेन्ट', 'ा', '▁', 'द', '▁', 'को', 'का', '-', 'को', 'ला', '▁कम्पनी', 'बाट', '▁निर्मित', '▁एक', '▁तर', 'ल']
```

---

## 5. Final Verdict: BPE vs Unigram
Based on the grid search results across both languages:
1. **Efficiency:** BPE yielded much better compression rates (lower fertility and higher characters per token). This means BPE will provide a longer effective context window for the Transformer model.
2. **Training Speed:** BPE trained nearly 8x faster than Unigram on the same hardware.

`BPE-10000` is the best tokenizer architecture for this specific dataset.
