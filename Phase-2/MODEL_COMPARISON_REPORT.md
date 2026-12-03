# Model Comparison (Hindi vs. Nepali)

## 1. Intrinsic Metrics Comparison

| Metric                       | Model H (Hindi) | Model L (Nepali) |
| :--------------------------- | :-------------: | :--------------: |
| **Validation Cross-Entropy** |   4.3332 nats   |    4.3632 nats   |
| **Perplexity (PPL)**         |      76.19      |       78.51      |
| **Bits-per-byte (BPB)**      |      0.6695     |      0.5449      |

Model H achieves slightly lower **validation cross-entropy and perplexity** than Model L (**4.3332 vs. 4.3632 nats** and **76.19 vs. 78.51 PPL**). However, Model L achieves lower **BPB (0.5449 vs. 0.6695)**, meaning fewer bits are required per byte on the evaluated validation text.

The PPL difference is relatively small. Since both models were trained on exactly **500M tokens**, the difference cannot be explained simply by training-data quantity. **Corpus composition, language characteristics, and tokenizer behavior** can also affect the results.

---

## 2. Attention Head Comparison

Both models show a mix of **local/positional attention** and **broader-context attention** across different layers and heads.

### Local / Positional Heads

Heads with **strong diagonal patterns and low mean attention distance** mainly focus on nearby previous tokens.

For Hindi, **Layer 5 Head 4** and **Layer 6 Head 3** have mean attention distances of about **1.6** and **1.2 tokens**.

For Nepali, **Layer 7 Head 1** and **Layer 7 Head 2** have distances of about **1.4 tokens**.

This shows that both models develop heads that focus strongly on nearby context.

### Broader-Context Heads

Some heads attend farther back in the sequence and therefore use a **broader context**.

For Hindi, **Layer 8 Head 1** reaches a mean attention distance of about **6.5 tokens**.

For Nepali, **Layer 9 Head 4** and **Layer 9 Head 6** reach about **7.1 tokens**, with other heads in Layers 9–11 also showing longer attention distances.

These can be described as **broader-context heads** and may be **content-sensitive**. However, attention distance alone does not prove a specific semantic function or reasoning ability.


### Model H vs. Model L (Differences in Attention)

Both models develop a mixture of **local/positional heads** and **broader-context heads**. Local heads are identified by **strong diagonal patterns and low mean attention distance**, such as Hindi **L6-H3 (~1.2 tokens)** and Nepali **L7-H1/H2 (~1.4 tokens)**. These heads mainly focus on nearby previous tokens.

Broader-context heads attend farther back in the sequence and may be **content-sensitive**. For example, Hindi **L8-H1** reaches about **6.5 tokens**, while Nepali **L9-H4/H6** reach about **7.1 tokens**. These longer distances show broader contextual access, but do not by themselves prove a specific semantic function.

The main difference is that **both models show similar types of attention patterns**, rather than one model developing a completely different attention structure. Nepali has some particularly long-range heads in Layers 9–11, while Hindi also develops long-range heads mainly in deeper layers. Overall, both models learn a combination of **local context and broader contextual attention**, despite the different resource levels.

## Resource-Level Comparison: Model H vs. Model L

The main difference between the two models is their **resource setting**. Hindi is the higher-resource language, while Nepali is the lower-resource language. However, both models were trained on the same **500M-token budget** and used the same **~25M-parameter Transformer architecture**, so the comparison is not simply about the amount of training data.

### Data Size and Quality

The Hindi corpus had a broader and more established source base, with a large contribution from **IndicMonoDoc** and additional manually collected data from sources such as Hindi Wikipedia, Wikisource, Wiktionary, Wikibooks, and Wikiquote.

The Nepali corpus used **IndicCorp v2 and FineWeb2**, together with manually collected data from Nepali Wikimedia sources and several **news and web sources**. This gave Nepali a more varied collection of sources, although it represents a lower-resource data setting overall.

Both corpora went through the same major **cleaning, language filtering, deduplication, and noise-removal pipeline**. Therefore, the comparison is not between clean Hindi data and raw Nepali data; both training datasets were processed carefully before training.

### Linguistic Characteristics

Hindi and Nepali are closely related **Indo-Aryan languages** and share several structural features, but they also differ in **morphology and grammatical agreement**. For example, their **ergative and verb-agreement patterns** are not identical. These differences may create different learning demands for the same model capacity.

### Script

Both Hindi and Nepali use the **Devanagari script**, so script differences are unlikely to explain the performance gap in this experiment. This makes the comparison useful because both models share the same writing system.

### Tokenizer and Fertility

Both models use separate **10K-vocabulary BPE tokenizers with Metaspace**, which preserves word boundaries.

Tokenizer behavior can still differ between the languages because the same vocabulary size does not mean the same number of tokens is needed to represent text. This is referred to as **tokenizer fertility**. Higher fertility can make a fixed context window and model capacity work harder.

The lower **BPB of Nepali (0.5449 vs. 0.6695)** is therefore an interesting result, although it does not by itself prove that the Nepali tokenizer is better.

### Overall Gap

Despite the different resource levels, the intrinsic performance gap is relatively small. Hindi achieves **PPL 76.19**, compared with **78.51 for Nepali**. Since both models received the same 500M-token training budget and had similar model capacity, the lower-resource setting did not lead to a large performance disadvantage in this experiment.

The remaining difference may reflect the interaction of **data composition and quality, linguistic characteristics, preprocessing, and tokenizer behavior**, rather than training-data quantity alone. Overall, the results suggest that **resource level alone does not determine performance** when the training budget and model capacity are controlled.





---

## 4. Final Model Checkpoints (Weights)

The final trained weights (`.pt` checkpoint files) for both Model H (Hindi) and Model L (Nepali), representing the state after the complete 500M-token pretraining runs, are hosted externally.

**Download Links (Google Drive):**
*   [Phase 2 Best Model Weights](https://drive.google.com/drive/folders/1pfx0oC9-BbVyk0vOgh3JBx2my25hiFzs?usp=sharing)
