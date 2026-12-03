# Bonus: Nepali Model without Positional Embeddings

## 1. Ablation Setup

As a bonus experiment, I trained an ablated version of the Nepali model to study the effect of **positional embeddings**.

The standard model uses **Learned Absolute Positional Embeddings**:

```python
self.pos_emb = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])

pos = torch.arange(0, T, dtype=torch.long, device=device)
x = self.tok_emb(idx) + self.pos_emb(pos)
```

For the ablation, the positional embedding was removed:

```python
x = self.tok_emb(idx)
```

The other major settings were kept the same. The model remained a **12-layer, 6-head, ~25M-parameter decoder-only Transformer** with a **512-token context length** and a **500M-token training budget**.

## 2. What Changes without Positional Embeddings?

Without **Learned Absolute Positional Embeddings**, the model no longer receives an explicit representation of each token's position.

The model still uses **causal self-attention**, so future tokens are masked. However, it loses the explicit positional signal that helps the model learn **word order, sentence structure, and sequence progression**.

## 3. Intrinsic Evaluation

| Metric               | Standard Nepali | No-Pos Nepali |
| :------------------- | --------------: | ------------: |
| **Validation CE**    |     4.3632 nats |   4.4154 nats |
| **Perplexity (PPL)** |           78.51 |         82.71 |
| **BPB**              |          0.5449 |        0.5525 |

The No-Pos model performs worse on all three metrics. **PPL increases from 78.51 to 82.71**, while CE increases from **4.3632 to 4.4154 nats**.

However, PPL alone does not tell us whether the generated text is meaningful. The generation examples provide a clearer picture of what changes without positional embeddings.

## 4. Generation Results

The No-Pos model was evaluated at temperatures **0.0, 0.5, 1.0, and 1.5**, using **Top-K = 50** for sampling.

| Temperature      | BLEU-4 | chrF++ | ROUGE-L | Distinct-1 | Distinct-2 |  Rep Rate |
| :--------------- | -----: | -----: | ------: | ---------: | ---------: | --------: |
| **0.0 (Greedy)** |   0.68 |  11.98 |    0.11 |      0.108 |      0.224 | **70.3%** |
| **0.5**          |   0.42 |  15.17 |    0.10 |      0.186 |      0.490 | **37.5%** |
| **1.0**          |   0.37 |  16.63 |    0.17 |      0.292 |      0.810 |  **6.5%** |
| **1.5**          |   0.33 |  15.88 |    0.11 |      0.325 |      0.897 |  **2.1%** |

The main issue is the high **repetition rate** at low temperature. At greedy decoding, the model has a **70.3% Rep-2 rate**. Increasing temperature reduces repetition and increases diversity, but does not necessarily improve coherence.

## 5. Qualitative Generation Analysis

The generated examples show that the model does not completely lose the topic. Instead, it often produces relevant text but has difficulty maintaining **sentence progression, coherence, and repetition control**.

### Repetition and Loss of Sentence Progression

For example, given the prompt:

> `सुशासनका दृष्टिकोणबाट हामीले अहिले अंगीकार गरेको मान्यता र रणनीतिहरू पूर्णतया असफल भए । ती असफलताका सैद्धान्तिक र संरचनागत पक्षहरू विश्लेषण गरी नयाँ बाटो`
> (**From the perspective of good governance, the principles and strategies we have adopted have completely failed. After analysing their theoretical and structural aspects, a new path...**)

The model generated:

> `अवलम्बन गर्न सकिन्छ । यसका लागि हामीले विभिन्न चरणहरू अवलम्बन गरेका छौं । हामीले हाम्रो लक्ष्य र लक्ष्यलाई पूरा गर्न सक्यौं भने हामी सफल हुन सक्छौं । हामीले हाम्रो लक्ष्य र लक्ष्यलाई पूरा गर्न सक्यौं भने हामी सफल हुन सक्छौं ।`

> (**can be adopted. For this, we have followed various steps. If we can achieve our goals, we can succeed. If we can achieve our goals, we can succeed.**)

The beginning is related to the prompt, but the model then repeats the same idea instead of continuing naturally. This shows a clear **loss of sentence progression and repetition control**.

### Repeated Phrase Loops

A second example uses the prompt:

> `१८ माघ २०७२, दिनको ११ बजे म मन्त्रिपरिषद् सचिवालय सिंहदरबार पुगें। २०४७ सालयताका प्रधानमन्त्रीले आफ्नो पद बहाली गरेपछिको पहिलो निर्णय`
> (**On 18 Magh 2072, at 11 a.m., I reached the Cabinet Secretariat at Singha Durbar. The first decision taken by Prime Ministers after assuming office since 2047...**)

The model generated:

> `मन्त्रिपरिषद्को निर्णयअनुसार मन्त्रीपरिषद्को निर्णयअनुसार मन्त्रीपरिषदको निर्णयअनुसार नै मन्त्रीपरिषद्को निर्णय हो । मन्त्रीपरिषद्को निर्णयअनुसार मन्त्रीपरिषदको निर्णयअनुसार मन्त्री`

> (**according to the Cabinet's decision, according to the Cabinet's decision, according to the Cabinet's decision...**)

The model gets trapped in a repeated phrase instead of developing the information in the prompt. This is a strong example of the **repetition failure**.

### Topic Association but Weak Context Following

A third example uses a sports-related prompt:

> `गुवाहाटी (भारत)बाट श्रीलोचन राजोपाध्यायगुवाहाटीमा शुक्रबारदेखि सुरु भएको दक्षिण एसियाली खेलकुद (साग`
> (**From Guwahati, India, Shrilochan Rajopadhyay... the South Asian Games (SAAG), which began in Guwahati on Friday...**)

The model generated:

> `) को आयोजना तथा नेपाल खेलकुद (साग) को आयोजना तथा नेपाल खेलकुद (साग) को आयोजना तथा नेपाल खेलकुद (साग) को आयोजना...`

> (**the organisation of the South Asian Games and Nepal sports...**)

The model stays around the **SAAG/sports topic**, but repeatedly returns to the same phrases instead of following the specific context of the article. This suggests that it can retain **broad topic associations**, but has difficulty maintaining the exact sequence and continuation.

### Effect of Temperature

At **temperature 1.0**, repetition becomes much lower, but the generated text can still lose coherence. For example, the Cabinet example repeatedly uses:

> `पद पाएर पनि` (**even after getting the position**)

while the surrounding sentence becomes inconsistent.

At **temperature 1.5**, diversity increases further, but the outputs contain more grammatical and semantic inconsistencies. Therefore, increasing temperature reduces repetition, but does not restore the structure lost by removing positional embeddings.

## 6. Attention Analysis

The attention heatmaps show that the No-Pos model still develops **structured causal attention patterns**. Therefore, attention does not completely collapse without positional embeddings.

However, without explicit positional embeddings, the model has less direct information about **token positions**. This is consistent with the generation results: the model can still use context, but has more difficulty maintaining **sequence structure and progression**.

## 7. Conclusion

Removing **Learned Absolute Positional Embeddings** does not completely destroy the Nepali language model. The No-Pos model still achieves measurable language-modeling performance and can generate text related to the input context.

However, the generated examples show clear problems with **repetition, sentence progression, and coherence**, especially under greedy decoding. The standard Nepali model performs better on the intrinsic metrics and shows better overall generation behavior.

Overall, the ablation shows that **positional embeddings provide an important signal for sequence structure in autoregressive Transformers**. Without them, the model can still learn useful statistical and contextual patterns, but it has greater difficulty maintaining the correct order, progression of the generated text,Long-range order-dependent relationships and Local syntactic patterns.
