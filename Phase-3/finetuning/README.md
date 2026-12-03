# Phase-3 — Fine-Tuning and Analysis

## 1. Fine-Tuning Methodology
Both models were already pre-trained on large Hindi and Nepali corpora in Phase 2, so they already knew how to read and understand the two languages. In Phase 3, we wanted them to learn a specific skill: **logical reasoning**.

To do this, we used a technique called **Answer-Only Masked Loss** (a form of Supervised Fine-Tuning). The idea is:
- We gave the model text: the premise, the reasoning chain, and the answer.
- But we **masked the answer tokens**, to focus the model on the tokens in the reasoning chain. The loss was only calculated on the premise and the reasoning chain tokens.
- This forced every gradient update to specifically improve the model's ability to predict the tokens in the reasoning chain, instead of wasting compute on the answer tokens.

We also lowered the learning rate to `5e-5` (roughly 10x smaller than Phase 2 pretraining). This was important to prevent **Catastrophic Forgetting** a problem where fine-tuning on a new task can accidentally overwrite and destroy the base language knowledge the model built during pretraining.

## 2. Final Comparison Tables and Error Analysis

### Model Performance Comparison
We evaluated both models on held-out test examples using **Exact Match Accuracy** the model's answer must exactly match the ground-truth answer token.

| Metric | Model H (Hindi) | Model L (Nepali) |
|--------|-----------------|------------------|
| Pretrained Baseline (before FT) | 0.00% | 0.00% |
| Reasoning Exact Match (after FT) | **17.50%** | **20.00%** |

Before fine-tuning, both models scored exactly 0% because they had never seen the reasoning format. After fine-tuning on 8,000 synthetic reasoning examples, both models learned the reasoning structure and jumped above 0%. However, the overall accuracy is still low, which the error analysis below explains.

### Error Analysis

**Out-Of-Distribution (OOD) Hallucination:**
When we looked at the actual generated text for the failed examples, both models produced the correct *structure* of an answer. For example:
```
सोच: A > B, B > C. उत्तर: C
```
The format was right. But the actual names they placed inside (like `C`) were wrong — they were names hallucinated from the training set rather than the actual test entity. This is called **OOD (Out-Of-Distribution) generalization failure**. The 25M-parameter model memorized specific training names instead of learning the abstract rule that whatever `C` is, if `A > B` and `B > C`, then `A` is the biggest.

Here are two real examples taken directly from `test_predictions_hindi.json`:

**Example 1 — Three-Hop (Wrong Answer)**
```
Prompt : दशक की तुलना में नेहा कम अमीर है। (Compared to Dashak, Neha is less rich.)
          नेहा तारा से अमीर है। (Neha is richer than Tara.)
          तारा, तरफ के मुकाबले ज़्यादा अमीर है। (Tara is richer than Taraf.)
          कौन सबसे गरीब है? सोच: (Who is the poorest? Think:)

True Answer : तरफ (Taraf)   (a new OOD name the model never saw in training)

Model Output : "कविता > नेहा और नेहा > किरण, इसलिए कविता > किरण। (Kavita > Neha and Neha > Kiran, therefore Kavita > Kiran.)
               किरण > उधर, इसलिए कविता > उधर। (Kiran > Udhar, therefore Kavita > Udhar.)
               अतः सबसे गरीब उधर है। उत्तर: उधर" (Hence the poorest is Udhar. Answer: Udhar)

FT Prediction : उधर (Udhar)   ❌ (hallucinated — "उधर" was a common training name)
```
Notice that the model's Chain-of-Thought is structurally perfect — it correctly follows the `A > B, B > C` format and even uses `इसलिए` (therefore) correctly. But the names `कविता` (Kavita), `किरण` (Kiran), and `उधर` (Udhar) are all from the training set. The model completely replaced the test names (`दशक`, `तरफ`) with familiar training names and then answered based on those hallucinated names.

---

**Example 2 — One-Hop (Wrong Answer)**
```
Prompt : दशक की तुलना में ठहर कम भारी है। (Compared to Dashak, Thahar is less heavy.)
          कौन ज़्यादा भारी है? उत्तर: (Who is heavier? Answer:)

True Answer : दशक (Dashak)   (present in the prompt)

Model Output : "कलर > उतर, इसलिए कविता > उतर। (Kalar > Utar, therefore Kavita > Utar.)
               अतः सबसे अमीर कविता है। उत्तर: कविता" (Hence the richest is Kavita. Answer: Kavita)

FT Prediction : कविता (Kavita)   ❌ (completely hallucinated — "कविता" doesn't even appear in the prompt!)
```
This is an even more extreme failure. The prompt contains only two names (`दशक` and `ठहर`), and the correct answer is simply `दशक`. But the finetuned model ignores the prompt entirely and answers with `कविता` — a name it apparently memorized as a very common answer during training. It even hallucinated the word `अमीर` (richest) when the prompt asked about `भारी` (heavy)! This proves the model is not reading the prompt at all; it is just pattern-matching.

**Format Hallucination (Mode Collapse):**
Another severe issue in both models is **Mode Collapse**. Because the models saw so many Chain-of-Thought examples during training, they became completely overfit to the step-by-step format.

Notice in Example 2 above, the prompt ends with `उत्तर:` (Answer:). It does *not* end with `सोच:` (Think:). For direct questions, the model is supposed to just output the final name instantly. However, the model completely ignores this and forcefully hallucinates a full Chain-of-Thought anyway. Here is a fresh direct-question example from the test set:

```
Prompt : धवन से नवीन अधिक भारी है। कौन ज़्यादा भारी है? उत्तर:
         (Naveen is heavier than Dhawan. Who is heavier? Answer:)

True Answer : नवीन (Naveen)

Model Output : "गौरव > आशीष और आशीष > गौरव, इसलिए आशीष > गौरव।
               (Gaurav > Ashish and Ashish > Gaurav, therefore Ashish > Gaurav.)
               अतः सबसे भारी आशीष है। उत्तर: आशीष है।"
               (Hence the heaviest is Ashish. Answer: Ashish)

FT Prediction : आशीष (Ashish)  ❌
```
The answer is a direct one-hop comparison. Both `नवीन` and `धवन` are right there in the prompt. But the model completely ignored them and generated a fake reasoning chain with entirely new hallucinated names — `गौरव` (Gaurav) and `आशीष` (Ashish) — neither of which appears in the prompt. The model has forgotten how to answer simply and always defaults to the Chain-of-Thought mode.

**Repetition / Generation Loop:**
A third error type appears across **69 out of 78 wrong predictions (88% of all failures)** in the Hindi test set. Once the model generates its answer, it cannot stop. It keeps repeating `उत्तर: X है। उत्तर: X है। उत्तर: X है...` (Answer: X. Answer: X. Answer: X...) in an infinite loop until the maximum token limit is hit. This happens because the model was never explicitly trained with an EOS (End-of-Sequence) signal within the reasoning format. It learns that `उत्तर:` should always be followed by more text, so it keeps generating until the generation is forcibly cut off. You can clearly see this in Example 1 above — the full output ends with a long chain of repeated `उत्तर: उधर है।` statements.

**Summary of Error Types (Hindi, 78 wrong predictions):**

| Error Type | Count | % of Failures |
|---|---|---|
| Name Hallucination (OOD names from training) | 69 | 88% |
| Repetition / Generation Loop | 69 | 88% |
| Empty / Truncated Prediction | 9 | 12% |

Note: Most failures have multiple error types simultaneously (e.g., a single prediction can hallucinate a name AND loop endlessly).

**Loss Curves:**
The graphs below show how the validation loss changed during fine-tuning.

![Hindi Loss Curve](../results/hindi/ft_loss_curve.png)
![Nepali Loss Curve](../results/nepali/ft_loss_curve.png)

The key thing is that the **validation loss plateaus very early** it drops at the start and then goes completely flat while training continues. This is a classic sign of **overfitting**: the model has memorized the training set (training loss kept going down) but it cannot apply what it learned to new, unseen examples (validation loss stops improving). This directly explains the low exact-match accuracy  the model knows how to format the answer, but it fails to substitute the correct variable names for new entities.


## 3. Pretrain vs. Finetune Attention Comparison
The heatmaps below show what each token is "looking at" in the previous tokens when predicting the next word. Each row is a token, and each column is a token it can attend back to. A dark blue cell means the model is paying a lot of attention to that word; a pale/white cell means it is mostly ignoring it. We plot three layers — early (Layer 1), middle (Layer 7), and late (Layer 12) — to see how attention behavior changes with depth.

### Hindi — Layer 1 (Early Layer)
![Hindi Layer 1](../results/hindi/attention_plots/example_3/layer_1.png)

In Layer 1, both the pretrained and finetuned models look very similar. Attention is mostly "local" — each word mostly attends to the word immediately before it (you can see this as a bright diagonal band just below the main diagonal). This is completely normal. The first layer is mostly doing basic word-to-word bookkeeping and has not yet learned any semantic reasoning. **There is no meaningful difference here between pretrained and finetuned**, which tells us that fine-tuning did not change how the model handles raw word sequences in its first layer.

### Hindi — Layer 7 (Middle Layer)
![Hindi Layer 7](../results/hindi/attention_plots/example_3/layer_7.png)

This is where the first real difference appears. Look at the annotated (bottom) heatmaps closely:

- **Pretrained (Left):** The attention in the middle rows (words like `कम`, `भारी`, `है।`) is relatively spread out — values like `0.32`, `0.20`, `0.28` are distributed across several columns. The model is still mixing information from several past words simultaneously.
- **Finetuned (Right):** Look at the row for `कम` — you can see a very dark `0.71` concentration on a single earlier token (`ऊहर`), and the `है।` row shows a `0.60` anchor on `ऊहर` too. **The fine-tuned model starts collapsing its attention to one dominant word as early as layer 7.** This "winner-take-all" collapsing is the model locking onto the first entity variable it can find, rather than reasoning across the whole sentence.

### Hindi — Layer 12 (Final Layer — Decision Layer)
![Hindi Layer 12](../results/hindi/attention_plots/example_3/layer_12.png)

This is the most critical layer — it feeds directly into the output prediction. The difference here is stark:

- **Pretrained (Left, bottom row = `:` token):** Look at the bottom row (`:`). The attention weights are `0.26` on `उत्तर`, `0.17` on `है?`, `0.13` on `है।` — spread across the grammar tokens at the end of the sentence. The model is scanning the question structure.
- **Finetuned (Right, bottom row = `:` token):** Look at the same bottom row. There is a massive **`0.67`** concentration on `दशक` — the very first word of the sentence — and everything else is near zero. The fine-tuned model has completely stopped reading the question. It just jumps straight to the first entity it saw and uses it as the answer. This is the visual "smoking gun" that proves the model is doing pattern-matching, not reasoning.

---

### Nepali — Layer 1 (Early Layer)
![Nepali Layer 1](../results/nepali/attention_plots/example_3/layer_1.png)

Just like Hindi, Nepali's Layer 1 looks nearly identical before and after fine-tuning. Both show a clean near-diagonal pattern, with attention concentrated on the immediately preceding token. This confirms that early-layer behavior is stable and that fine-tuning only meaningfully impacts how deeper layers process information.

### Nepali — Layer 7 (Middle Layer)
![Nepali Layer 7](../results/nepali/attention_plots/example_3/layer_7.png)

- **Pretrained (Left):** Attention in middle rows like `_को` and `बदी` spreads across tokens like `0.39`, `0.44`, `0.40` — moderate spreading across multiple words.
- **Finetuned (Right):** Notice the `_को` row — there is a single massive `0.78` on `बदी`, with everything else near zero. And the final `:-` row shows a strong `0.76` on the very last token. **The collapse is even more extreme in Nepali than in Hindi at Layer 7**, likely because Nepali's BPE tokenizer produces more fragmented subwords, causing the model to anchor even harder on specific tokens to compensate.

### Nepali — Layer 12 (Final Layer)
![Nepali Layer 12](../results/nepali/attention_plots/example_3/layer_12.png)

The Nepali Layer 12 tells the same story as Hindi, but even more clearly. Look at the bottom row of the finetuned heatmap (the `:-` token — the model's state just before it generates the final answer). The attention has collapsed onto just one or two early tokens in the sentence, with everything else near zero. The pretrained model's bottom row, by contrast, has its attention spread more evenly across the question-word tokens like `छ?` and `उत्तर`. Fine-tuning pushed Nepali's final layer into the exact same shortcut — anchor onto an early entity, ignore the actual logical chain.

**Overall Takeaway from Attention Analysis:** Across both languages and all three layers, fine-tuning only changes the behavior of the deeper layers (7 and 12). The early layers (Layer 1) remain stable and unchanged. The deeper layers, especially the final Layer 12 that decides the output, develop a "first entity shortcut" in both Hindi and Nepali after fine-tuning. This is not reasoning — it is pattern-matching disguised as reasoning.

## 4. Data Scale, Quality, and Tokenizer Factors (Model H vs Model L)

### The Data Difference
The two models started from very different base corpora:
- **Model H (Hindi):** Trained on a large, clean dataset of about **500M tokens**, mostly from Wikipedia and reliable public sources. The text is well-formatted and grammatically consistent.
- **Model L (Nepali):** Nepali has far fewer high-quality digital resources, so the corpus was a mix of Wikipedia, web scrapes, and OCR-processed text. This introduced real problems: spelling mistakes, spacing inconsistencies, and grammar errors. One specific recurring error was an incorrect space before the genitive particle `को` (e.g., writing `{A} को` instead of `{A}को`).

### How the Tokenizer Was Affected
BPE tokenizers learn how to split words into subwords by analyzing patterns in the training corpus. When the corpus has inconsistent spacing, the tokenizer learns the wrong patterns. For Nepali, the noisy data caused the tokenizer to split common words into many small, broken subword pieces. This means the Nepali model had to use more of its 25M parameters just to handle basic vocabulary, leaving less capacity for learning complex reasoning.


### The Surprising Conclusion
Given all these disadvantages for Nepali, you would naturally expect Model H (Hindi) to score higher on the reasoning test. But the actual results showed the opposite: **Nepali (20.00%) slightly outperformed Hindi (17.50%)**.

This is a critical finding. It tells us that the quality of the base pretraining data and the tokenizer was **not the primary bottleneck** for this task. Both models, regardless of their language quality differences, hit the exact same fundamental wall: a **25M-parameter architecture is simply too small** to learn the abstract rule of variable substitution (transitivity). The model size limit dominated everything else.

---

## 🔗 Phase 3 Deliverables (Google Drive)

**[Google Drive Repository - Phase 3 Checkpoints & Results](https://drive.google.com/drive/folders/1rB1sUuO8R49y_ifh_3L_G_qKErQw80Z2?usp=sharing)**

The folder above contains:
- The fine-tuned weights (`best.pt` and `latest.pt`) for Model H and Model L.
- The `test_predictions_*.json` files (Qualitative Examples).
- The loss curves (Training Logs) and attention heatmaps.
- Generated reasoning train,val and test data
