# Phase-2 Tokenizer Migration Report

## 1. Problem: Spacing Problems in Phase 1

During Phase 1, BPE tokenizers for Hindi and Nepali were trained using a standard pipeline:
*   **Pre-tokenizer:** `Whitespace()`
*   **Decoder:** `BPEDecoder()`

While this successfully compressed text and maintained vocabulary limits, it introduced a critical flaw during the **decoding** phase.

Because `Whitespace()` aggressively splits text on spaces and discards the spatial information, the standard BPE decoder had no way of knowing whether two adjacent tokens were originally part of the same word or separate words. 

This resulted in **corrupt, fragmented text generation**, where spaces were arbitrarily injected between subwords:
*   **Original:** `राम फुटबल खेलिरहेको थियो`
*   **Phase 1 BPE Output:** `राम फुटबल खे लिरहेको थियो` *(Notice the broken 'खे लिरहेको')*

For highly agglutinative and morphologically rich languages like Hindi and Nepali (where suffixes are heavily chained), injecting spaces destroys the semantic meaning of the text.

---

## 2. Solution: Transitioning to Metaspace

We migrated tokenization pipeline to the **Metaspace** architecture. 

### How Metaspace Fixes the Problem
Instead of treating spaces as delimiters to be discarded, Metaspace treats spaces as a visible character attached to the beginning of the following word. 

1.  **Metaspace Pre-tokenizer:** Replaces all spaces with a meta-character `▁` (U+2581) and prepends it to words *before* BPE merging begins. 
    *   *Example:* `"राम खेल"` becomes `['▁राम', '▁खेल']`.
2.  **Implicit Subword Tracking:** If a word is split into subwords by the BPE algorithm, only the *first* subword contains the `▁` symbol. Subsequent subwords do not. This tracks word boundaries.
3.  **Metaspace Decoder:** During text generation, the decoder concatenates all tokens together, strips the `▁` symbol, and replaces it with a standard space.

### Code Implementation Changes
```python
# OLD (Phase 1)
tokenizer.pre_tokenizer = Whitespace()
tokenizer.decoder = BPEDecoder()
trainer = BpeTrainer(continuing_subword_prefix="##", ...)

# NEW (Phase 2)
tokenizer.pre_tokenizer = Metaspace()
tokenizer.decoder = MetaspaceDecoder()
trainer = BpeTrainer(...)
```

---

## 3. Results & Validation

We retrained both the 10k-vocabulary tokenizers using the new architecture and validated them using `verify_spacing.py`. The results showed **100% fidelity in encode-decode round trips**, completely eliminating spurious whitespaces.

The Metaspace tokenizers excel at splitting complex, agglutinative words into their root morphemes, while the decoder stitches them back together.

### Hindi Validation Examples

**Example 1: Morphological Splitting**
*   **Original:** `आत्मनिर्भरता और जिम्मेदारियों का अंतर्राष्ट्रीयकरण आवश्यक है।`
*   **Tokens:** `['▁आत्मनिर्भर', 'ता', '▁और', '▁जिम्मेदार', 'ियों', '▁का', '▁अंतर', '्राष्ट्रीय', 'करण', '▁आवश्यक', '▁है।']`
*   **Decoded:** `आत्मनिर्भरता और जिम्मेदारियों का अंतर्राष्ट्रीयकरण आवश्यक है।`
*   *Note: Roots and suffixes are separated (`आत्मनिर्भर + ता`, `जिम्मेदार + ियों`, `अंतर + ्राष्ट्रीय + करण`) while the decoding is flawless.*

**Example 2: Punctuation Handling**
*   **Original:** `क्या आप विश्वविद्यालय में 'प्रौद्योगिकी' का अध्ययन कर रहे हैं?`
*   **Tokens:** `['▁क्या', '▁आप', '▁विश्वविद्यालय', '▁में', "▁'", 'प्र', 'ौ', 'द्योग', 'िकी', "'", '▁का', '▁अध्ययन', '▁कर', '▁रहे', '▁हैं?']`
*   **Decoded:** `क्या आप विश्वविद्यालय में 'प्रौद्योगिकी' का अध्ययन कर रहे हैं?`

### Nepali Validation Examples

**Example 1: Agglutinative Stacking**
*   **Original:** `विश्वविद्यालयहरूमा नेपालीभाषीहरू अन्तर्राष्ट्रियकरण सिक्दैछन्।`
*   **Tokens:** `['▁विश्वविद्यालय', 'हरूमा', '▁नेपाली', 'भाष', 'ी', 'हरू', '▁अन्तर्राष्ट्रिय', 'करण', '▁सिक्', 'दै', 'छन्।']`
*   **Decoded:** `विश्वविद्यालयहरूमा नेपालीभाषीहरू अन्तर्राष्ट्रियकरण सिक्दैछन्।`
*   *Note: Segmentation of "नेपालीभाषीहरू" (Nepali speakers): `नेपाली` (Nepali) + `भाष` (Language root) + `ी` (speaker modifier) + `हरू` (plural). The Metaspace decoder perfectly rejoins these 4 separate tokens into a single coherent word.*

**Example 2: Postpositions and Punctuation**
*   **Original:** `राम फुटबल खेलिरहेको थियो; तर, आज पानी पर्दैछ!`
*   **Tokens:** `['▁राम', '▁फुटबल', '▁खेल', 'िरहेको', '▁थियो', ';', '▁तर,', '▁आज', '▁पानी', '▁पर्', 'दै', 'छ', '!']`
*   **Decoded:** `राम फुटबल खेलिरहेको थियो; तर, आज पानी पर्दैछ!`
*   *Note: Punctuation like semicolons and exclamation marks are perfectly maintained.*

---

## 4. Conclusion

Note that the initial `Whitespace` BPE implementation in Phase 1 was not wrong.

*   **Phase 1 Objective:** The goal of Phase 1 was to build a tokenizer capable of reading raw text, compressing it efficiently into a fixed 10K vocabulary, and mapping it to integer IDs to feed a neural network. My Phase 1 tokenizer accomplished this perfectly, achieving excellent fertility and UNK rates. In Phase 1, text generation (decoding) was not the objective.
*   **Phase 2 Objective:** As phase 2 introduces the requirement of autoregressive text generation. Models must now spit out tokens that are decoded back into human-readable text. So I upgraded the tokenizer pipeline with `Metaspace` pre-tokenizers and decoders for phase 2. 

This ensures that my downstream Transformer models are evaluated on accurate textual output.
