# Phase 2: Hindi Report

## 1. Architectural Components & Tensor Shapes

### A. Causal Masking
*   **Implementation:** I manually implemented an upper-triangular causal mask using `torch.tril(torch.ones(seq_len, seq_len))`. This mask is registered as a buffer in the `MultiHeadCausalAttention` module and applied before the softmax function by filling masked positions with `-inf`.
    ```python
    # Setup in __init__
    self.register_buffer('bias', torch.tril(torch.ones(cfg["max_seq_len"], cfg["max_seq_len"]))
                                      .view(1, 1, cfg["max_seq_len"], cfg["max_seq_len"]))
    
    # Applied in forward pass before softmax
    att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
    ```
*   **Verification:** Codebase includes a `run_unit_tests()` function that proves the model cannot see the future. It passes a dummy sequence, perturbs the token at position `t=7`, and asserts mathematically that the logits at positions `0` through `6` remain unchanged (difference `< 1e-5`).
*   **What breaks if removed:** The model would cheat during training by "looking ahead" at the next token `t+1` to predict it, resulting in a loss near zero. During autoregressive generation, it would completely break since future tokens don't exist.

### B. Linear Projection & Weight Tying
*   **Implementation:** The final layer is a linear projection from `d_model` (384) to `vocab_size` (10000) that produces the next-token logits.
*   **Weight Tying:** I explicitly tied the weights of the `lm_head` to the input token embedding matrix (`self.lm_head.weight = self.tok_emb.weight`).
    ```python
    self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
    self.lm_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
    
    # Weight tying to save parameters
    self.lm_head.weight = self.tok_emb.weight
    ```
*   **Parameter Saving:** Because `vocab_size` is 10,000 and `d_model` is 384, the projection matrix requires `10,000 * 384 = 3,840,000` parameters. By tying the weights, I save exactly 3.84 million parameters, which is around 15% of the total parameter budget (25M), which in turn allowed me to reallocate that budget to increasing the depth of the transformer layers.

### C. Positional Embeddings
*   **Choice:** I used **Learned Absolute Positional Embeddings** (`nn.Embedding(max_seq_len, d_model)`).
    ```python
    self.pos_emb = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])
    
    # Applied in forward pass
    pos = torch.arange(0, T, dtype=torch.long, device=device)
    x = self.tok_emb(idx) + self.pos_emb(pos)
    ```
*   **Reason:** I chose it because of its simplicity and fast computation. A simple lookup table is extremely fast, highly stable to train, and avoids the complicated math required by other methods.
*   **Sequence Length Constraint:** Because the learned absolute positional embedding table contains only positions 0–511, the model is constrained to a hard maximum sequence length of 512 tokens. If a sequence of length 513 is passed, it results in an IndexError. This limit is more than enough memory, as the upcoming Phase 3 logical tasks will require a sequence length of at most ~200 tokens.

### D. Layer Normalization
*   **Choice:** I used **Pre-LayerNorm** (normalization applied *before* the attention and feed-forward blocks, with a residual connection bypassing it).
    ```python
    # Forward pass of Transformer Block
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  # Pre-norm for attention
        x = x + self.mlp(self.ln_2(x))   # Pre-norm for feed-forward
        return x
    ```
*   **Reason:** Pre-norm is empirically proven to be significantly more stable for deep Transformer stacks (like our 12-layer model). In Post-norm, the gradients must pass through both the sub-layer and the normalization, leading to vanishing/exploding gradients early in training. Pre-norm guarantees an uninterrupted gradient highway straight from the output to the first layer via the residual connections.

### E. Component Breakdown: Multi-Head Self-Attention
*   **Computes:** Projects input sequences into Query, Key, and Value vectors, computing a scaled dot-product attention to determine how much focus each token should place on previous tokens.
*   **Tensor Shapes:** 
    *   Input `x`: `(Batch, Seq_Len, 384)`
    *   Q, K, V: `(Batch, 6, Seq_Len, 64)` *(where 6 is n_heads and 64 is d_k)*
    *   Attention Weights: `(Batch, 6, Seq_Len, Seq_Len)`
    *   Output: `(Batch, Seq_Len, 384)`
*   **Scaling Factor ($1/\sqrt{d_k}$):** The attention scores are scaled down by the square root of the head dimension ($\sqrt{64} = 8$). Without this scaling, the dot products of $Q$ and $K$ can grow extremely large in magnitude. Large dot products push the softmax function into its flat regions, leading to extremely small gradients (vanishing gradients) which stops the model from learning. Scaling keeps the variance of the dot products around 1, ensuring healthy gradient flow.
*   **What breaks if removed:** The model would lose all context of the sequence. It would degenerate into a simple bag-of-words or Markov chain, completely incapable of resolving long-range dependencies, grammar, or coreference.

### F. Component Summary (Tensor Shapes & Ablation)

| Component | Computes | Tensor Shapes | What breaks if removed? |
| :--- | :--- | :--- | :--- |
| **Token Embeddings** | Maps vocabulary IDs to dense vectors. | Input: `(B, T)`. Output: `(B, T, 384)`. | Cannot process integer IDs into math vectors; model fails entirely. |
| **Positional Embeddings** | Adds absolute spatial information. | Table: `(512, 384)`. Output: `(B, T, 384)`. | Model becomes a "bag of words" with zero understanding of syntax/word order. |
| **Causal Mask** | Upper-triangular matrix of `-inf`. | Mask: `(1, 1, 512, 512)`. | Model "looks ahead" into the future, cheating during training and failing at generation. |
| **Multi-Head Attention** | Scaled dot-product attention for context. | Q,K,V: `(B, 6, T, 64)`. Out: `(B, T, 384)`. | Model cannot resolve context, coreferences, or grammar dependencies across tokens. |
| **Layer Normalization** | Zero-mean, unit-variance normalization. | Input/Output: `(B, T, 384)`. | Deep stacks suffer exploding/vanishing gradients and completely fail to converge. |
| **Feed-Forward (FFN)** | Non-linear expansion (`4*d_model`). | Hidden: `(B, T, 1536)`. Out: `(B, T, 384)`. | Model loses non-linearity; becomes unable to memorize complex facts or patterns. |
| **LM Head (Projection)**| Linear projection to vocab probabilities. | Weight: `(10000, 384)`. Out: `(B, T, 10000)`.| Cannot convert hidden states back into actual word predictions. |

---

## 2. Training Objective & Checkpointing
*   **Objective:** The model is trained using the standard Causal Language Modeling objective. We compute the Cross-Entropy loss between the predicted logits at position `t` and the actual target token at `t+1`, averaged over all positions and batches.
*   **Checkpoint Adherence:** Our `save_ckpt()` function strictly conforms to the rubric. Every saved `.pt` file contains a dictionary with:
    1. `model`: Model weights (`raw_model.state_dict()`)
    2. `optimizer`: Optimizer state (AdamW momentum buffers)
    3. `scheduler`: Scheduler state (Current step for Cosine Decay)
    4. `step`: Current training microstep
    5. `config`: The full JSON configuration dictionary used for that run.

---

## 3. Language Modeling and Attention Evaluation

### 3.1 Intrinsic Metrics
| Metric | Model H (Hindi) |
| :--- | :--- |
| **Validation Cross-Entropy** | 4.3332 nats |
| **Perplexity (PPL)** | 76.19 |
| **Bits-per-byte (BPB)** | 0.6695 |

### 3.2 Discussion on Metrics
* **Cross-Entropy Loss:** Measures how surprised the model is by the correct next word. Lower is better.
* **Perplexity (PPL):** A more readable version of loss. A score of 76 means the model is usually guessing between 76 likely tokens for the next position.
* **Bits-per-byte (BPB):** Measures how many bits of information are needed to encode a single byte of text. Lower is better because it means the model is highly efficient at compressing the language.

**Analysis:**
The Hindi model achieved a Perplexity of 76.19 and a Bits-per-byte of 0.6695. Because the Hindi dataset (Wikipedia) was relatively large and clean, the model became quite confident in predicting specific words, achieving a strong baseline for the 25M parameter regime.

---

## 4. Generation Metrics Evaluation & Suitability

We evaluated generation on **200 held-out validation samples** using different temperature values. For the sampling-based settings, we used **Top-K Sampling with k=50**, which limits the next-token selection to the 50 most likely tokens.

| Temperature | BLEU-4 | chrF++ | ROUGE-L | Distinct-1 | Distinct-2 | Repetition Rate |
|---:|---:|---:|---:|---:|---:|---:|
| **0.0 (Greedy)** | 0.74 | 8.19 | 0.79 | 0.051 | 0.096 | **76.3%** |
| **0.5** | 0.79 | 11.72 | 0.40 | 0.128 | 0.364 | **35.3%** |
| **1.0** | 0.33 | **13.35** | 0.40 | 0.216 | **0.678** | **9.7%** |
| **1.5** | 0.19 | 13.18 | 0.77 | 0.252 | **0.811** | **2.7%** |

### 4.1 Reference-Based Generation Metrics

**BLEU-4, chrF++, and ROUGE-L** compare the generated continuation with the reference continuation from the held-out dataset.

- **BLEU-4:** Measures the overlap of 1- to 4-gram sequences between the generated text and the reference. The score ranges from **0.19 to 0.79**, with the highest value of **0.79 at temperature 0.5**. The score decreases at higher temperatures, showing that the generated text becomes less similar to the specific reference continuation.

- **chrF++:** Measures character-level overlap between the generated text and the reference. The score ranges from **8.19 to 13.35**, with the highest value of **13.35 at temperature 1.0**. Character-level matching can capture partial similarity between words even when the complete words are different, which can be useful for Hindi.

- **ROUGE-L:** Measures the longest common subsequence between the generated text and the reference. The score ranges from **0.40 to 0.79**, with the highest value of **0.79 at temperature 0.0**. The higher score at greedy decoding indicates greater overlap with the reference at this setting.

These metrics show that **reference similarity changes with temperature**. However, they have an important limitation for open-ended generation. A model can produce a grammatically correct and coherent continuation that is different from the single reference continuation and still receive a low score.

**Overall:** BLEU-4, chrF++, and ROUGE-L are useful for measuring **similarity to the reference**, but they are not sufficient for judging open-ended generation quality. They should be interpreted together with diversity metrics and qualitative analysis.

### 4.2 Diversity and Repetition Metrics

**Distinct-1 and Distinct-2** measure the proportion of unique unigrams and bigrams in the generated text. Higher values indicate greater lexical diversity. **Repetition Rate** measures how much the generated text repeats previously generated n-grams, so lower values generally indicate less repetition.

The results show a clear change as temperature increases. At temperature 0.0, the **Repetition Rate is 76.3%** and **Distinct-2 is 0.096**, showing highly repetitive generation. At temperature 1.0, the repetition rate decreases to **9.7%**, while Distinct-2 increases to **0.678**. At temperature 1.5, diversity increases further, with **Distinct-2 reaching 0.811** and repetition falling to **2.7%**.

These metrics are useful for open-ended generation because they do not require a reference continuation. They directly show how diverse or repetitive the generated text is. However, high diversity does not necessarily mean better generation, since highly diverse text can also be incoherent or unrelated to the prompt.

**Overall:** Distinct-1, Distinct-2, and Repetition Rate are informative for measuring **diversity and repetition**, but they cannot measure coherence or correctness by themselves. Therefore, they should be combined with qualitative evaluation.

### 4.3 Temperature Analysis

#### Temperature 0.0 — Greedy Decoding

At temperature 0.0, the model uses **greedy decoding**, selecting the highest-probability next token at each step.

This setting produced strong repetition. The **Repetition Rate was 76.3%**, while **Distinct-2 was only 0.096**. The qualitative samples also show repeated phrases appearing multiple times.

For example, the model repeatedly generated phrases such as:

> `अपने घर में ही रहकर...`

This shows that greedy decoding can lead to repetitive generation for this model.

#### Temperature 0.5

At temperature 0.5, the generated text becomes more diverse than greedy decoding. The repetition rate decreases from **76.3% to 35.3%**, while Distinct-2 increases from **0.096 to 0.364**.

BLEU-4 also reaches its highest value of **0.79** at this temperature. However, the generated text still contains noticeable repetition.

#### Temperature 1.0 — Practical Trade-off

Temperature 1.0 provides a better balance between diversity and repetition.

The repetition rate decreases to **9.7%**, while Distinct-2 increases to **0.678**. chrF++ also reaches its highest value of **13.35** at this temperature.

The qualitative samples show more varied text compared with temperatures 0.0 and 0.5, while still producing recognizable Hindi sentences in many cases.

Therefore, **temperature 1.0 provides a practical trade-off between diversity and coherence** for this model. It is not the best setting for every metric, but it provides a reasonable balance between the competing objectives.

#### Temperature 1.5 — High Diversity

At temperature 1.5, the model produces the highest diversity. **Distinct-2 reaches 0.811**, while the repetition rate decreases to only **2.7%**.

However, the qualitative samples show reduced coherence and weaker connection to the original topic in some cases. The model sometimes produces text that is grammatically plausible but does not remain strongly related to the input context.

This shows a trade-off: **higher temperature increases diversity but can reduce coherence and semantic consistency**.

### 4.4 Qualitative Analysis

The generated samples support the trends observed in the quantitative metrics.

At temperature 0.0, the model frequently enters repetitive loops. At temperature 0.5, the output becomes more varied but still contains repeated phrases. At temperature 1.0, the output becomes substantially more diverse while remaining reasonably coherent in many examples. At temperature 1.5, the output is highly diverse but shows more cases of topic drift and reduced semantic consistency.

The samples also suggest that the **25M-parameter Hindi model sometimes loses the broader context of the prompt**, especially at higher temperatures. The model can produce locally reasonable text while moving away from the original topic. The attention analysis can provide further evidence about whether the model is relying more on local or long-range context.

### 4.5 Overall Interpretation

The results show a clear trade-off between **reference similarity, diversity, repetition, and coherence**.

- Lower temperatures produce more predictable but more repetitive text.
- Higher temperatures increase lexical diversity and reduce repetition.
- Very high temperatures can reduce semantic coherence.
- BLEU-4, chrF++, and ROUGE-L are useful for measuring **similarity to a reference**, but are limited for open-ended generation.
- Distinct-1, Distinct-2, and Repetition Rate are useful for measuring **diversity and repetition**, but cannot measure coherence by themselves.
- Based on the combined quantitative and qualitative results, **temperature 1.0 provides a reasonable balance between diversity and coherence for this model**.

## 5. Attention Head Behavior

The attention analysis was performed on the Hindi Model H using attention heatmaps, per-head attention entropy, and mean attention distance. The heatmaps were generated for early, middle, and late layers (Layers 1, 6, and 12) and for multiple attention heads. Four Hindi example sentences were also used to examine how attention changes for different linguistic relationships.

### 5.1 Attention Entropy and Mean Attention Distance

![Attention Statistics Heatmap](./Hindi_Final/Outputs/Evaluation_Results/attention_stats_heatmap.png)

Two statistics were used to analyze the attention heads:

- **Attention Entropy:** Measures how concentrated or distributed the attention weights are. Lower entropy indicates that a head concentrates its attention on fewer positions, while higher entropy indicates more diffuse attention.
- **Mean Attention Distance:** Measures the average positional distance between a query token and the tokens it attends to. A lower value indicates more local attention, while a higher value indicates that the head attends farther back in the sequence.

The results show that attention behavior varies across both layers and heads. The early layers contain heads with relatively high mean attention distances around 4 tokens, but several heads also show strong diagonal patterns in the heatmaps. This indicates that the model does not use exactly the same attention pattern in every head, even at shallow depths.

From Layers 4 to 8, several heads become strongly local. For example, the mean attention distance falls to around 1--3 tokens for multiple heads, with some of the lowest values appearing around Layers 6 and 7. These heads concentrate much of their attention near the current token and therefore show a clear local-attention pattern.

At the same time, other heads in these layers attend farther back. For example, Layer 6 Head 5 has a mean attention distance of about 6 tokens, while Layer 8 Heads 1 and 3 have distances above 6 tokens. This shows that different heads specialize in different positional ranges rather than all heads becoming local or long-range together.

The later layers again contain several heads with larger attention distances. Layer 9 Head 2 and Head 6 reach about 5.8 and 6.0 tokens respectively, while Layer 10 Head 3 reaches about 6.4 tokens. Layer 11 also contains several heads with distances above 5 tokens. Therefore, the deeper part of the network contains several heads that can access substantially earlier positions in the sequence.

Overall, the results suggest **head specialization across layers**. Some heads remain strongly local, while others develop broader attention patterns. The model therefore does not follow a simple rule such as "early layers are local and late layers are long-range." Instead, local and longer-range attention patterns coexist, with their relative strength changing across layers and heads.

### 5.2 Local Attention Patterns

The heatmaps provide clear visual evidence of local attention in several heads.

![Attention Heatmaps - Example 1](./Hindi_Final/Outputs/Attention_Heatmaps/attention_heatmaps_1.png)

In Example 1, many heads in Layer 1 show attention concentrated close to the diagonal. Since the diagonal represents nearby query-key positions, this pattern indicates that these heads mainly use nearby previous tokens.

A similar pattern is visible in Layer 6, particularly in Heads 1 and 3. Layer 6 Head 3 shows a particularly clear diagonal structure, where successive query positions place substantial attention on nearby preceding positions.

These patterns are consistent with **local or positional attention behavior**. Such heads can provide information from nearby context when predicting the next token. However, the heatmaps alone do not prove that a particular head is performing a specific grammatical operation such as noun-verb matching. Therefore, the interpretation here is limited to the observable attention pattern.

### 5.3 Longer-Range Attention Patterns

Some heads show a noticeably different behavior. Instead of concentrating mainly around the diagonal, they place stronger attention on positions that are farther back in the sequence.

For example, the attention statistics show mean distances above 5 tokens for several heads in Layers 8--11. Layer 8 Head 1 has a mean distance of approximately 6.5 tokens, while Layer 8 Head 3 is approximately 6.3 tokens. Layer 10 Head 3 reaches approximately 6.4 tokens.

These values indicate that some heads use a broader portion of the available context. The corresponding heatmaps also contain attention regions away from the immediate diagonal.

This provides evidence for **longer-range attention behavior**. However, a large mean distance by itself does not prove that the head is performing semantic reasoning. The attention may be influenced by positional structure, sentence boundaries, or specific token patterns. Therefore, these heads are described as long-range or broader-context heads rather than definitively as "reasoning heads."

### 5.4 Entropy and Head Specialization

The entropy results further support the presence of different attention behaviors.

Several heads in the middle layers have relatively low entropy. For example, Layer 7 Head 3 has an entropy of approximately 0.50, while Layer 6 Head 3 has approximately 1.05. Lower entropy means that these heads concentrate their probability mass on a smaller number of positions.

In contrast, many heads in the early layers have entropy values around 1.8--2.0, indicating more distributed attention. The entropy therefore does not simply increase or decrease with layer depth.

An important observation is that **different heads within the same layer can behave differently**. For example, in Layer 7, Head 3 has much lower entropy than several other heads in the same layer. Similarly, Layer 8 contains heads with both relatively low entropy and large mean attention distances.

This suggests that the model develops different forms of attention specialization across its heads. Some heads concentrate strongly on a small number of positions, while others distribute attention over a wider context.

### 5.5 Attention on Coreference Examples

Four examples were selected to examine attention on sentences containing entities and later references:

1. `आकाश भारत में रहता है। उसे वहाँ की संस्कृति बहुत पसंद है और वह हमेशा इसकी तारीफ करता है।`
2. `आकाश एक बहुत होनहार छात्र है, वह हमेशा अपनी कक्षा में प्रथम आता है।`
3. `भारत एक विशाल देश है, इसकी अर्थव्यवस्था तेजी से बढ़ रही है।`
4. `छात्र मैदान में खेल रहे हैं, उन्होंने अपना होमवर्क पूरा कर लिया है।`

The corresponding attention heatmaps were generated for Layers 1, 6, and 12 and for three heads at each selected layer.

![Attention Heatmaps - Example 2](./Hindi_Final/Outputs/Attention_Heatmaps/attention_heatmaps_2.png)

Example 2 contains the name **आकाश** followed later by **वह**. The later-layer heatmaps show that attention is not restricted only to the immediately preceding tokens. Some attention is distributed over earlier positions in the sentence.

However, the annotated Layer 12 attention table does not show a single clear, dominant connection from **वह** directly to **आकाश**. Therefore, the result should not be interpreted as direct proof that this head has learned explicit pronoun-coreference resolution.

![Annotated Attention - Example 2](./Hindi_Final/Outputs/Attention_Annotated/Example_2/attention_annotated_ex2_L12_H3.png)

Instead, the example demonstrates that the model can maintain attention over earlier parts of the sentence, providing access to information that may be relevant to interpreting later tokens.

A similar pattern appears in Example 3, which contains **भारत** followed by **इसकी**.

![Annotated Attention - Example 3](./Hindi_Final/Outputs/Attention_Annotated/Example_3/attention_annotated_ex3_L12_H1.png)

The later tokens continue to attend to earlier parts of the sentence, but the attention is distributed across multiple positions rather than forming a single one-to-one connection between **इसकी** and **भारत**. Thus, the heatmap provides evidence of contextual information flow, but not enough evidence to claim that the head explicitly performs coreference resolution.

### 5.6 Overall Interpretation

The attention analysis shows that the Hindi model has developed **different attention patterns across layers and heads**.

- **Local heads:** Several heads show strong diagonal attention and low mean attention distance, indicating a preference for nearby tokens.
- **Longer-range heads:** Several heads, particularly in the middle and later layers, have mean attention distances above 5 tokens, indicating broader contextual access.
- **Concentrated heads:** Low-entropy heads focus their attention on a relatively small number of positions.
- **Diffuse heads:** Higher-entropy heads distribute attention over a larger number of positions.
- **Head specialization:** Different heads within the same layer can show substantially different entropy and distance values.

Therefore, the attention results support the conclusion that the model does not use a single uniform attention strategy. Instead, different heads learn different patterns of local and broader-context attention.

The attention analysis should be interpreted as an analysis of **attention behavior**, rather than direct proof of specific linguistic functions. In particular, long-range attention does not by itself prove semantic reasoning or coreference resolution. Stronger claims about the function of an individual head would require additional controlled experiments.

---

## 6. Hyperparameter Search and Final Refinement

Before the final 500M-token training run, I performed a **hyperparameter search** over learning rate, warmup, regularization, and gradient clipping. The search provided a useful starting configuration, but the selected settings did not perform well when used for the complete training run.

### Initial Full Run

I first used the configuration obtained from the hyperparameter search for the full training run. However, the model showed poor validation performance, reaching a **validation PPL of around 180**. This showed that the short hyperparameter search did not fully predict the model's behavior over the complete 500M-token training run.

### Manual Refinement

Based on the initial training behavior and **standard Transformer training practices**, I refined several training settings:

* **Learning rate:** reduced from **`0.0005` to `0.0003`** for more conservative parameter updates.
* **Gradient clipping:** changed from **`0.5` to `1.0`** to allow slightly larger updates while still preventing extreme gradient spikes.
* **Minimum learning rate:** changed from **`0` to `3e-5`**, so the learning rate did not decay completely to zero.
* **Warmup:** kept at approximately **10% of training (~763 optimizer steps)** for a gradual increase in learning rate.
* **Dropout:** kept at **`0.05`**.
* **Weight decay:** kept at **`0.1`**.
* **Effective batch size:** kept at **128**.
* **Context length:** kept at **512 tokens**.
* **Model size:** kept at approximately **25M parameters**.

### Final Result

These refinements produced a much better training run. The validation **PPL decreased from around 180 in the initial run to 76.19**, with a final validation **CE of 4.3332 nats**.

This shows that the hyperparameter search was useful as a **starting point**, but the short-run results did not directly transfer to the full 500M-token training run. The final configuration therefore combined **search-based initialization, observations from the initial run, and standard Transformer training practices**.


## Final Model Checkpoints

The trained weights (`.pt` checkpoint files) for this model can be found at the following link:
*   [Phase 2 Best Model Weights (Google Drive)](https://drive.google.com/drive/folders/1pfx0oC9-BbVyk0vOgh3JBx2my25hiFzs?usp=sharing)
