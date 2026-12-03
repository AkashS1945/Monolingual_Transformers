# Phase 2: Nepali Report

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
| Metric | Model L (Nepali) |
| :--- | :--- |
| **Validation Cross-Entropy** | 4.3632 nats |
| **Perplexity (PPL)** | 78.51 |
| **Bits-per-byte (BPB)** | 0.5449 |

### 3.2 Discussion on Metrics

* **Cross-Entropy Loss:** Measures how surprised the model is by the correct next token. Lower is better.
* **Perplexity (PPL):** A more readable version of cross-entropy. A lower PPL indicates better next-token prediction.
* **Bits-per-byte (BPB):** Measures the average number of bits required to represent each byte of text according to the model. Lower is better and is useful for comparing languages with different tokenizers.

**Analysis:** The Nepali model achieved a validation cross-entropy of **4.3632 nats**, corresponding to a **Perplexity of 78.51**. Its **BPB was 0.5449** on the held-out Nepali text. Compared with the Hindi model, the Nepali model has a slightly higher validation cross-entropy and perplexity, indicating slightly higher uncertainty in next-token prediction. However, its lower BPB shows better byte-level compression on the evaluated text. This difference also highlights why BPB is useful when comparing models that use different tokenizers and languages.


---

## 4. Generation Metrics Evaluation & Suitability

To evaluate generation quality, we generated continuations for **200 held-out validation samples** using different temperature settings. For sampling-based generation, **Top-K Sampling with k=50** was used to restrict the next-token choices to the 50 highest-probability tokens.

| Temp             | BLEU-4 | chrF++    | ROUGE-L | Distinct-1 | Distinct-2 | Rep Rate  |
| :--------------- | :----- | :-------- | :------ | :--------- | :--------- | :-------- |
| **0.0 (Greedy)** | 0.74   | 8.19      | 0.79    | 0.051      | 0.096      | **76.3%** |
| **0.5**          | 0.79   | 11.72     | 0.40    | 0.128      | 0.364      | **35.3%** |
| **1.0**          | 0.33   | **13.35** | 0.40    | 0.216      | **0.678**  | **9.7%**  |
| **1.5**          | 0.19   | 13.18     | 0.77    | 0.252      | **0.811**  | **2.7%**  |

### 4.1 Reference-Based Metrics: BLEU, ROUGE-L, and chrF++

* **BLEU-4:** Measures overlap of 1- to 4-token sequences between the generated text and the reference continuation. Higher values indicate greater overlap with the reference.
* **ROUGE-L:** Measures similarity based on the longest common subsequence between the generated text and the reference.
* **chrF++:** Measures character-level n-gram overlap. This can be useful for Nepali because character-level matching can capture partial similarities between related word forms.

The scores vary considerably with temperature. BLEU-4 is highest at **0.5 (0.79)**, while chrF++ is highest at **1.0 (13.35)**. ROUGE-L is highest at **0.0 (0.79)** and **1.5 (0.77)**.

These metrics should not be interpreted as complete measures of open-ended generation quality. They compare the generated continuation with one particular reference continuation. A generated sentence can be reasonable or fluent while using different wording from the reference and therefore receiving a lower overlap score. Therefore, BLEU, ROUGE-L, and chrF++ are useful for measuring **reference similarity**, but they should be considered together with diversity and qualitative evaluation.

### 4.2 Diversity and Repetition Metrics

The reference-based metrics are complemented by **Distinct-1, Distinct-2, and Repetition Rate**, which measure properties of the generated text itself.

* **Distinct-1:** Measures the proportion of unique unigrams in the generated text. Higher values indicate greater lexical diversity.
* **Distinct-2:** Measures the proportion of unique bigrams. Higher values indicate greater diversity in short token sequences.
* **Repetition Rate:** Measures the proportion of repeated n-grams. Lower values generally indicate less repetitive generation.

The effect of temperature is clearly visible in these metrics. At **temperature 0.0**, the repetition rate is very high at **76.3%**, while Distinct-2 is only **0.096**. As temperature increases, repetition decreases and diversity increases.

At **temperature 1.0**, the repetition rate falls to **9.7%** and Distinct-2 increases to **0.678**. At **temperature 1.5**, repetition falls further to **2.7%** and Distinct-2 reaches **0.811**.

These results show that diversity increases as the sampling temperature increases. However, higher diversity does not automatically mean better generation, since excessive randomness can also reduce coherence.

### 4.3 Effect of Temperature on Generation

#### Temperature 0.0 — Greedy Decoding

At temperature 0.0, the model uses **greedy decoding**, selecting the highest-probability next token at every step.

The generated text shows strong repetition, reflected by the **76.3% repetition rate** and very low **Distinct-2 of 0.096**. This indicates that deterministic decoding can cause the model to repeatedly follow the same high-probability token sequences.

#### Temperature 0.5

At temperature 0.5, the generated text becomes more varied than greedy decoding. The repetition rate decreases from **76.3% to 35.3%**, while Distinct-2 increases from **0.096 to 0.364**.

This setting also gives the highest BLEU-4 score (**0.79**) among the tested temperatures, indicating greater similarity to the reference continuations under this evaluation.

#### Temperature 1.0 — Best Observed Trade-off

At temperature 1.0, the model shows a much better balance between diversity and repetition.

The repetition rate decreases to **9.7%**, while Distinct-2 increases to **0.678**. The chrF++ score is also highest at **13.35**.

Qualitatively, the generated Nepali text is generally more varied while remaining recognizable as Nepali. Some samples, however, show topic drift or weaker connection to the original context.

Therefore, **temperature 1.0 provides the best observed trade-off in these experiments** between diversity and repetition. It should not be considered universally optimal, but it was the most balanced setting among the tested temperatures.

#### Temperature 1.5 — High Diversity

Temperature 1.5 produces the highest diversity, with **Distinct-1 = 0.252** and **Distinct-2 = 0.811**, while the repetition rate falls to only **2.7%**.

However, the reduction in repetition comes with a decrease in reference similarity, with BLEU-4 falling to **0.19**. Qualitative inspection also shows weaker contextual consistency and greater topic drift in some samples.

This demonstrates the trade-off between **diversity and coherence**: increasing temperature reduces repetitive behavior but can also make the generated continuation less closely connected to the input context.

### 4.4 Overall Generation Analysis

The temperature sweep shows a clear trade-off between deterministic generation, diversity, and contextual consistency.

* **Temperature 0.0:** Very repetitive, with the highest repetition rate (**76.3%**).
* **Temperature 0.5:** Less repetitive and shows the highest BLEU-4 (**0.79**).
* **Temperature 1.0:** Provides the best observed balance, with **9.7% repetition** and **0.678 Distinct-2**.
* **Temperature 1.5:** Produces the highest diversity (**0.811 Distinct-2**) but also greater topic drift and lower reference similarity.

Overall, the results show that temperature strongly affects the generation behavior of the 25M-parameter Nepali model. Lower temperatures produce more predictable but repetitive text, while higher temperatures produce more diverse but less contextually consistent text. Therefore, generation quality cannot be judged using a single metric; **reference-based metrics, repetition/diversity statistics, and qualitative inspection need to be considered together**.


## 5. Attention Head Behavior

The attention analysis was performed on the Nepali Model L using attention heatmaps, per-head attention entropy, and mean attention distance. The heatmaps were generated for early, middle, and late layers (Layers 1, 6, and 12) and for multiple attention heads. Four Nepali example sentences were also used to examine how attention is distributed across different linguistic contexts.

### 5.1 Attention Entropy and Mean Attention Distance

![Attention Statistics Heatmap](./Nepali_Final/Outputs/Evaluation_Results/attention_stats_heatmap.png)

Two statistics were used to analyze the attention heads:

- **Attention Entropy:** Measures how concentrated or distributed the attention weights are. Lower entropy indicates that a head concentrates its attention on fewer positions, while higher entropy indicates more diffuse attention.
- **Mean Attention Distance:** Measures the average positional distance between a query token and the tokens it attends to. Lower values indicate more local attention, while higher values indicate that the head attends farther back in the sequence.

The results show substantial variation in attention behavior across both layers and heads. The first layer has mean attention distances between approximately **3.8 and 4.2 tokens** across its six heads. Therefore, even the early layers do not behave identically.

Several middle-layer heads show strongly local attention. For example, **Layer 7 Head 1 and Head 2 have mean attention distances of approximately 1.4 tokens**, indicating that these heads mainly focus on nearby positions. Layer 7 Head 3 also has a relatively local distance of approximately 2.2 tokens.

At the same time, some heads attend considerably farther back. The largest mean attention distances occur around **Layer 9**, where Head 4 and Head 6 both reach approximately **7.1 tokens**. Other heads in Layers 9--11 also show relatively large distances, indicating that these heads make use of a broader portion of the available context.

Interestingly, the mean attention distance does not continuously increase with layer depth. In Layer 12, the distances range from approximately **3.0 to 4.3 tokens**, which is lower than some of the values observed in Layers 9--11. Therefore, the model does not follow a simple pattern in which attention becomes increasingly long-range at every deeper layer.

Overall, the results suggest that **different attention heads specialize in different positional ranges**. Local and longer-range attention patterns coexist throughout the network.

### 5.2 Local Attention Patterns

![Attention Heatmaps - Example 2](./Nepali_Final/Outputs/Attention_Heatmaps/attention_heatmaps_2.png)

The attention heatmaps provide clear examples of local attention behavior.

In several heads, especially in the earlier and middle layers, the high-attention regions are concentrated close to the diagonal. A diagonal pattern means that a query token is placing substantial attention on nearby tokens.

For example, the Layer 6 and Layer 7 patterns show attention concentrated around nearby positions in several heads. This is consistent with **local attention behavior**, where the head primarily uses nearby context when processing the current token.

However, a diagonal pattern should not automatically be interpreted as a specific grammatical function. The heatmaps show that the attention is local, but they do not by themselves prove that a head is performing a particular operation such as noun-verb matching or n-gram tracking.

### 5.3 Longer-Range Attention Patterns

The mean attention distance also identifies heads that use broader context.

The clearest example is **Layer 9**, where Head 4 and Head 6 both have a mean attention distance of approximately **7.1 tokens**. Layer 9 Head 3 also reaches approximately **5.7 tokens**.

Several heads in Layer 10 and Layer 11 similarly show distances above 5 tokens. This indicates that these heads are not restricted to the immediately preceding tokens and can distribute attention over positions farther back in the sequence.

The heatmaps support this observation by showing attention regions that extend away from the immediate diagonal.

These results provide evidence of **longer-range attention**, but they do not by themselves prove semantic reasoning. A head attending to a distant position may be using positional information, sentence structure, or token-level relationships. Therefore, these heads are described as broader-context or long-range heads rather than definitively as reasoning heads.

### 5.4 Attention Entropy and Head Specialization

The entropy results further show that different heads behave differently.

The lowest entropy in the attention statistics is observed at **Layer 7 Head 2, with an entropy of approximately 0.46**. This indicates that the head has a highly concentrated attention distribution.

In contrast, **Layer 4 Head 5 has an entropy of approximately 1.93**, indicating a much more distributed attention pattern.

There is also considerable variation between heads within the same layer. For example, Layer 7 contains both a very low-entropy head and heads with considerably higher entropy. This shows that attention specialization occurs not only across layers but also among different heads within a layer.

The combination of entropy and mean attention distance is useful here. A head can have:

- **Low distance and low entropy:** focused attention on nearby positions.
- **High distance and low entropy:** focused attention on a specific earlier position.
- **High distance and higher entropy:** broader attention distributed across more distant positions.
- **Higher entropy:** more diffuse attention across multiple positions.

Therefore, the Nepali model shows multiple attention behaviors rather than a single uniform pattern.

### 5.5 Attention on Coreference Examples

Four Nepali examples were used to examine how attention behaves when an entity is introduced and referred to later in the sentence:

1. `आकाश नेपालमा बस्छ। उसलाई त्यहाँको संस्कृति धेरै मनपर्छ र ऊ सधैं यसको तारिफ गर्छ।`
2. `आकाश एक धेरै होनहार विद्यार्थी हो, ऊ सधैं आफ्नो कक्षामा प्रथम आउँछ।`
3. `नेपाल एक सुन्दर देश हो, यसको अर्थतन्त्र तीव्र गतिमा बढिरहेको छ।`
4. `विद्यार्थीहरु मैदानमा खेलिरहेका छन्, उनीहरुले आफ्नो गृहकार्य पूरा गरिसकेका छन्।`

The attention heatmaps were generated for Layers 1, 6, and 12 and for three heads at each selected layer. The code also generates annotated causal attention tables showing the exact attention weights assigned to previous tokens. :contentReference[oaicite:1]{index=1}

![Coreference Example 2 - Layer 12 Head 3](./Nepali_Final/Outputs/Attention_Annotated/Example_2/attention_annotated_ex2_L12_H3.png)

Example 2 contains the name **आकाश** followed later by the pronoun **ऊ**. The Layer 12 attention table shows that later tokens can distribute attention over several earlier positions rather than only the immediately preceding token.

This demonstrates that the model can access information from earlier parts of the sentence. However, the heatmap does not provide sufficient evidence to claim that this particular head explicitly performs pronoun-coreference resolution. The attention is distributed across multiple tokens rather than forming a single, unambiguous connection between **ऊ** and **आकाश**.

Therefore, the result is better interpreted as evidence of **contextual information flow** rather than direct proof of coreference resolution.

![Coreference Example 3 - Layer 12 Head 1](./Nepali_Final/Outputs/Attention_Annotated/Example_3/attention_annotated_ex3_L12_H1.png)

Example 3 contains **नेपाल** followed later by **यसको**. The annotated attention map again shows that later tokens can attend to earlier parts of the sentence.

The attention pattern indicates that information from earlier positions remains accessible in the deeper layer. However, because attention is distributed across multiple positions, it is not sufficient to conclude that the head has learned an explicit "यसको → नेपाल" coreference mechanism.

The same interpretation applies to the other examples involving multiple entities and later references. The heatmaps demonstrate how information can flow across the sequence, while the exact linguistic function of an individual head cannot be determined from attention weights alone.

### 5.6 Overall Interpretation

The attention analysis shows that the Nepali Model L has developed **different attention patterns across layers and heads**.

- **Local heads:** Several heads show strong diagonal patterns and low mean attention distance, indicating a preference for nearby tokens.
- **Longer-range heads:** Several heads, particularly around Layers 9--11, have mean attention distances above 5 tokens, showing broader contextual access.
- **Concentrated heads:** Low-entropy heads focus their attention on a relatively small number of positions.
- **Diffuse heads:** Higher-entropy heads distribute attention over a wider set of positions.
- **Head specialization:** Different heads within the same layer can have substantially different entropy and attention-distance values.

The most important observation is that the behavior is **not strictly determined by layer depth**. Some middle-layer heads are highly local, while some heads in deeper layers attend much farther back. This suggests that the model learns a mixture of local and broader-context attention patterns.

The coreference examples also show that later tokens can access information from earlier parts of the sentence. However, these visualizations should be interpreted as evidence of attention and contextual information flow rather than definitive proof of specific linguistic functions such as coreference resolution.

Overall, the attention analysis demonstrates that the Nepali Transformer has learned **specialized attention patterns across its heads**, with some heads focusing locally and others using a broader context.



## Final Model Checkpoints

The trained weights (`.pt` checkpoint files) for this model can be found at the following link:
*   [Phase 2 Best Model Weights (Google Drive)](https://drive.google.com/drive/folders/1pfx0oC9-BbVyk0vOgh3JBx2my25hiFzs?usp=sharing)
