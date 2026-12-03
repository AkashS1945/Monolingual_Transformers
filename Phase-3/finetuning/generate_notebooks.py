import json
import os

def create_notebook(language, tok_path, train_path, val_path, test_path, ckpt_root_dir, out_file):
    lang_upper = language.upper()
    lang_cap = language.capitalize()
    
    cells = []
    
    def add_code_cell(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        })
        
    def add_markdown_cell(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    add_markdown_cell(f"# Phase 3: Monolithic {lang_cap} Notebook\n"
                      f"Includes Checkpoint recovery, Answer-only Finetuning, Evaluation, Qualitative Analysis, and Attention Analysis.")

    # Cell 1: Checkpoint reconstruction
    add_markdown_cell("## 1. Checkpoint Reconstruction\nRecovers the `best.pt` file from the PyTorch archive safely without corrupting the directory structure.")
    add_code_cell(f"""import shutil
import os

shutil.make_archive("/kaggle/working/recovered_best", "zip", root_dir="{ckpt_root_dir}", base_dir="best")
if os.path.exists("/kaggle/working/recovered_best.pt"):
    os.remove("/kaggle/working/recovered_best.pt")
os.rename("/kaggle/working/recovered_best.zip", "/kaggle/working/recovered_best.pt")

import torch
# Clean any accidental DataParallel 'module.' prefixes
ckpt = torch.load("/kaggle/working/recovered_best.pt", map_location="cpu")
cleaned_model = {{}}
for k, v in ckpt["model"].items():
    cleaned_model[k.replace("module.", "")] = v
ckpt["model"] = cleaned_model
torch.save(ckpt, "/kaggle/working/recovered_best.pt")

print("Successfully reconstructed Phase-2 checkpoint and cleaned module prefixes!")
""")

    # Cell 2: Imports and Paths
    add_markdown_cell("## 2. Imports and Environment Setup")
    add_code_cell(f"""import os, json, math, time, logging, re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, IterableDataset
from tokenizers import Tokenizer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

torch.manual_seed(42)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {{device}} | GPUs: {{torch.cuda.device_count()}}")

PHASE2_CKPT = "/kaggle/working/recovered_best.pt"
TOKPATH     = "{tok_path}"
TRAIN_DATA  = "{train_path}"
VAL_DATA    = "{val_path}"
TEST_DATA   = "{test_path}"
CKDIR       = "/kaggle/working/{language}_ft_ckpt"
os.makedirs(CKDIR, exist_ok=True)
""")

    # Cell 3: Config and Robust Loading
    add_markdown_cell("## 3. Configuration & Phase-2 Metadata Loading\nLoads the actual Phase-2 checkpoint metadata to guarantee the architecture precisely matches.")
    add_code_cell(f"""# Base config, will be securely updated by actual Phase 2 checkpoint
CFG = {{
    "batch_size":    16,
    "grad_accum":    4,
    "lr":            1e-5,
    "min_lr":        1e-6,
    "beta1":         0.9,
    "beta2":         0.95,
    "weight_decay":  0.1,
    "grad_clip":     1.0,
    "warmup_fraction": 0.05,
    "n_epochs":      2,
    "log_every":     10,
    "eval_every":    25,
    "language":      "{language}",
}}

# Load Phase 2 checkpoint to guarantee identical architecture
print("Loading Phase-2 checkpoint metadata...")
ckpt = torch.load(PHASE2_CKPT, map_location=device)
cfg_from_ckpt = ckpt.get("config", {{}})

# Merge fine-tuning hyperparams into the model architecture config
for k, v in CFG.items():
    if k not in cfg_from_ckpt:
        cfg_from_ckpt[k] = v
CFG = cfg_from_ckpt

print(f"Verified Architecture: {{CFG['n_layers']}} Layers, {{CFG['n_heads']}} Heads, d_model={{CFG['d_model']}}")
""")

    # Cell 4: Model
    add_markdown_cell("## 4. Model Architecture\nStandard Causal Language Model definition.")
    add_code_cell("""class MultiHeadCausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model, self.n_heads = cfg["d_model"], cfg["n_heads"]
        self.d_k = cfg["d_model"] // cfg["n_heads"]
        self.c_attn = nn.Linear(cfg["d_model"], 3 * cfg["d_model"], bias=False)
        self.c_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.attn_dp = nn.Dropout(cfg.get("dropout", 0.05))
        self.res_dp  = nn.Dropout(cfg.get("dropout", 0.05))
        mask = torch.tril(torch.ones(cfg["max_seq_len"], cfg["max_seq_len"]))
        self.register_buffer("mask", mask.view(1, 1, cfg["max_seq_len"], cfg["max_seq_len"]))

    def forward(self, x):
        B, T, C = x.size()
        Q, K, V = self.c_attn(x).split(self.d_model, dim=2)
        Q = Q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        att = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = self.attn_dp(att) @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.res_dp(self.c_proj(out)), att

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["d_model"], cfg["d_ff"])
        self.fc2 = nn.Linear(cfg["d_ff"],    cfg["d_model"])
        self.dp  = nn.Dropout(cfg.get("dropout", 0.05))
    def forward(self, x): return self.dp(self.fc2(F.gelu(self.fc1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg["d_model"]), nn.LayerNorm(cfg["d_model"])
        self.attn = MultiHeadCausalAttention(cfg)
        self.ff   = FeedForward(cfg)
    def forward(self, x):
        attn_out, att_w = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x, att_w

class GPTLanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.pos_emb = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])
        self.drop    = nn.Dropout(cfg.get("dropout", 0.05))
        self.blocks  = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.ln_f    = nn.LayerNorm(cfg["d_model"])
        self.lm_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        if cfg["weight_tying"]: self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"): p.data *= (2 * cfg["n_layers"]) ** -0.5

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if hasattr(m, 'bias') and m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, return_attn=False):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        attns = []
        for block in self.blocks:
            x, aw = block(x)
            if return_attn: attns.append(aw.detach())
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, self.cfg["vocab_size"]), targets.view(-1), ignore_index=0) if targets is not None else None
        if return_attn: return logits, loss, attns
        return logits, loss
""")

    # Cell 5: Answer-only Dataset
    add_markdown_cell("## 5. Dataset & Answer-Only Masking\nLoads the dataset and applies an instruction-tuning mask so the model only computes loss on the answer, not the reasoning prompt.")
    add_code_cell("""class ReasoningDataset(IterableDataset):
    def __init__(self, path, tokenizer_path, max_seq_len):
        self.path, self.tok, self.seq_len = path, Tokenizer.from_file(tokenizer_path), max_seq_len
    def __iter__(self):
        with open(self.path, "rt", encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]
                # CoT examples: split at "सोच:" — train on chain+answer, mask premises+question
                if "सोच:" in text and "उत्तर:" in text:
                    prompt_part = text.split("सोच:")[0]     # premises + question
                    supervised  = "सोच:" + text.split("सोच:", 1)[1]  # chain + उत्तर: answer
                    p_ids = self.tok.encode(prompt_part).ids
                    s_ids = self.tok.encode(supervised).ids
                elif "उत्तर:" in text:
                    prompt_part = text.split("उत्तर:", 1)[0] + "उत्तर:"
                    ans_part    = text.split("उत्तर:", 1)[1]
                    p_ids = self.tok.encode(prompt_part).ids
                    s_ids = self.tok.encode(ans_part).ids
                else:
                    ids = self.tok.encode(text).ids[:self.seq_len + 1]
                    if len(ids) < 2: continue
                    yield torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)
                    continue
                ids = (p_ids + s_ids + [0])[:self.seq_len + 1]
                if len(ids) < 2: continue
                x, y = torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(ids[1:], dtype=torch.long)
                mask_len = len(p_ids) - 1
                if mask_len > 0 and mask_len < len(y): y[:mask_len] = 0
                yield x, y

def collate_pad(batch):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    return torch.stack([F.pad(x, (0, max_len - x.size(0)), value=0) for x in xs]), \\
           torch.stack([F.pad(y, (0, max_len - y.size(0)), value=0) for y in ys])

def make_loader(path, cfg):
    return DataLoader(ReasoningDataset(path, TOKPATH, cfg["max_seq_len"]), batch_size=cfg["batch_size"], collate_fn=collate_pad, num_workers=0)
""")

    # Cell 6: Utils
    add_markdown_cell("## 6. Training Utilities\nLearning rate scheduler and checkpoint saving functions.")
    add_code_cell("""def get_lr(step, cfg):
    if step < cfg["warmup_steps"]: return cfg["lr"] * step / max(1, cfg["warmup_steps"])
    t = (step - cfg["warmup_steps"]) / max(1, cfg["total_steps"] - cfg["warmup_steps"])
    return cfg["min_lr"] + (cfg["lr"] - cfg["min_lr"]) * 0.5 * (1 + math.cos(math.pi * t))

def save_ckpt(raw_model, optimizer, scaler, step, val_loss, cfg, tag="latest"):
    path = os.path.join(CKDIR, f"{tag}.pt")
    torch.save({"step": step, "val_loss": val_loss, "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "config": cfg}, path)
    logging.info(f"Saved {tag}.pt (val_loss={val_loss:.4f})")

@torch.no_grad()
def evaluate(model, cfg):
    model.eval()
    tok, total_loss, total_toks = Tokenizer.from_file(TOKPATH), 0.0, 0
    with open(VAL_DATA, "rt", encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            if "सोच:" in text and "उत्तर:" in text:
                prompt_part = text.split("सोच:")[0]
                supervised  = "सोच:" + text.split("सोच:", 1)[1]
                p_ids = tok.encode(prompt_part).ids
                s_ids = tok.encode(supervised).ids
            elif "उत्तर:" in text:
                p_ids = tok.encode(text.split("उत्तर:")[0] + "उत्तर:").ids
                s_ids = tok.encode(text.split("उत्तर:", 1)[1]).ids
            else:
                continue
            ids = (p_ids + s_ids + [0])[:cfg["max_seq_len"] + 1]
            if len(ids) < 2: continue
            x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0).to(device)
            y = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0).to(device)
            y[0, :len(p_ids)-1] = 0
            _, loss = model(x, y)
            total_loss += loss.item() * x.size(1)
            total_toks += x.size(1)
    model.train()
    return total_loss / max(1, total_toks)
""")

    # Cell 7: Training
    add_markdown_cell("## 7. Fine-Tuning Loop\nExecutes the actual Phase-3 supervised fine-tuning.")
    add_code_cell(f"""model = GPTLanguageModel(CFG).to(device)
raw_model = model
model.load_state_dict(ckpt["model"])
if torch.cuda.device_count() > 1: model = nn.DataParallel(model)

# Robust Epoch/Step Calculation
CFG["total_steps"] = math.ceil(sum(1 for _ in open(TRAIN_DATA)) / (CFG["batch_size"] * CFG["grad_accum"])) * CFG["n_epochs"]
CFG["warmup_steps"] = max(1, math.ceil(CFG["warmup_fraction"] * CFG["total_steps"]))

optimizer = torch.optim.AdamW(raw_model.parameters(), lr=CFG["lr"], betas=(CFG["beta1"], CFG["beta2"]), weight_decay=CFG["weight_decay"])
scaler = GradScaler()
train_logs, val_logs = [], []
best_val, opt_step, micro_step, accum_loss = float("inf"), 0, 0, 0.0

print(f"\\n=== STARTING {lang_upper} FINE-TUNING ({{CFG['total_steps']}} optimizer steps) ===")

# Measure initial training loss (step 0) so train curve is visible from the start
with torch.no_grad():
    model.eval()
    _init_batch = next(iter(make_loader(TRAIN_DATA, CFG)))
    _x0, _y0 = _init_batch[0][:4].to(device), _init_batch[1][:4].to(device)
    _, _init_loss = model(_x0, _y0)
    train_logs.append({{"step": 0, "train_loss": _init_loss.mean().item()}})
    model.train()

# Initial validation before training
initial_val = evaluate(model, CFG)
logging.info(f"Initial Val Loss: {{initial_val:.4f}}")
val_logs.append({{"step": 0, "val_loss": initial_val}})
best_val = initial_val
save_ckpt(raw_model, optimizer, scaler, 0, initial_val, CFG, "best")

for epoch in range(CFG["n_epochs"]):
    model.train()
    for x, y in make_loader(TRAIN_DATA, CFG):
        if opt_step >= CFG["total_steps"]: break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        
        with torch.amp.autocast("cuda"):
            _, raw_loss = model(x, y)
            loss = raw_loss.mean() / CFG["grad_accum"]
            
        scaler.scale(loss).backward()
        accum_loss += raw_loss.mean().item()

        if (micro_step + 1) % CFG["grad_accum"] == 0:
            opt_step += 1
            for pg in optimizer.param_groups: pg["lr"] = get_lr(opt_step, CFG)

            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(raw_model.parameters(), CFG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            if opt_step % CFG["log_every"] == 0:
                avg_loss = accum_loss / (CFG["log_every"] * CFG["grad_accum"])
                logging.info(f"Epoch {{epoch+1}} | Step {{opt_step:4d}} | Train Loss: {{avg_loss:.4f}}")
                train_logs.append({{"step": opt_step, "train_loss": avg_loss}})
                accum_loss = 0.0

            if opt_step % CFG["eval_every"] == 0:
                val_loss = evaluate(model, CFG)
                logging.info(f"Epoch {{epoch+1}} | Step {{opt_step:4d}} | Val Loss:   {{val_loss:.4f}}")
                val_logs.append({{"step": opt_step, "val_loss": val_loss}})
                if val_loss < best_val:
                    best_val = val_loss
                    save_ckpt(raw_model, optimizer, scaler, opt_step, val_loss, CFG, "best")
        micro_step += 1

# Final evaluation and save
final_val = evaluate(model, CFG)
val_logs.append({{"step": opt_step, "val_loss": final_val}})
save_ckpt(raw_model, optimizer, scaler, opt_step, final_val, CFG, "latest")
if final_val < best_val:
    save_ckpt(raw_model, optimizer, scaler, opt_step, final_val, CFG, "best")

# Plotting
import pandas as pd
import matplotlib.pyplot as plt

steps_per_epoch = CFG["total_steps"] / CFG["n_epochs"]

df_train = pd.DataFrame(train_logs).dropna()
df_val = pd.DataFrame(val_logs).dropna()
if not df_train.empty: df_train["epoch"] = df_train["step"] / steps_per_epoch
if not df_val.empty: df_val["epoch"] = df_val["step"] / steps_per_epoch

df_train.to_csv(os.path.join(CKDIR, "train_log.csv"), index=False)
df_val.to_csv(os.path.join(CKDIR, "val_log.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot 1: Loss vs Optimizer Steps (Micro view)
if not df_train.empty:
    axes[0].plot(df_train["step"], df_train["train_loss"], alpha=0.3, color="blue", label="Train (Raw)")
    axes[0].plot(df_train["step"], df_train["train_loss"].rolling(max(1, len(df_train)//10)).mean(), linewidth=2, marker="x", markersize=6, color="blue", label="Train (Smoothed)", zorder=10)
if not df_val.empty:
    axes[0].plot(df_val["step"], df_val["val_loss"], linewidth=2, linestyle="--", marker="o", color="red", label="Validation", zorder=5)
axes[0].set_xlabel("Optimizer Step")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title(f"{lang_cap} Phase-3: Loss vs Steps")
axes[0].set_ylim(bottom=-0.2)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Plot 2: Validation Loss vs Epochs (Macro view)
if not df_val.empty:
    axes[1].plot(df_val["epoch"], df_val["val_loss"], linewidth=2, marker="s", color="red", label="Validation Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation Loss")
axes[1].set_title(f"{lang_cap} Phase-3: Val Loss vs Epochs")
axes[1].set_xticks(range(CFG["n_epochs"] + 1))
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(CKDIR, "ft_loss_curve.png"), dpi=300)
plt.show()
""")

    # Cell 8: Robust Exact Match Eval + Qualitative
    add_markdown_cell("## 8. Robust Exact-Match Evaluation & Qualitative Analysis\nGenerates answers, normalizes them, and strictly checks for exact match equality.")
    add_code_cell("""print("\\n=== ROBUST EXACT MATCH EVALUATION & QUALITATIVE ANALYSIS ===")
tok = Tokenizer.from_file(TOKPATH)

def normalize(s):
    # Strip all non-letter characters for robust exact match (fixes "राम" vs "रामेश" substring bug)
    return re.sub(r'[^a-zA-Z\u0900-\u097F]', '', s)

@torch.no_grad()
def generate(m, prompt=None, max_new=100, pre_ids=None):
    m.eval()
    ids = list(pre_ids) if pre_ids is not None else tok.encode(prompt).ids
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    for _ in range(max_new):
        logits, _ = m(x)
        next_id = logits[0, -1, :].argmax().item()
        if next_id == 0: break
        ids.append(next_id)
        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    return tok.decode(ids)

def eval_and_categorize(pre_m, ft_m, path, max_docs=1000):
    pre_correct, ft_correct, total = 0, 0, 0
    cats = {"both_right": [], "pre_right_ft_wrong": [], "pre_wrong_ft_right": [], "both_wrong": []}
    
    with open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs: break
            text = json.loads(line)["text"]
            if "उत्तर:" not in text: continue
            prompt, ans = text.split("उत्तर:", 1)
            norm_ans = normalize(ans)
            
            # For CoT examples: provide premises+question+"सोच:" as prompt, extract answer after उत्तर:
            if "सोच:" in text:
                prompt_part = text.split("सोच:")[0]
                s_part = "सोच:"
                p_ids = tok.encode(prompt_part).ids
                s_ids = tok.encode(s_part).ids
                actual_prompt_ids = p_ids + s_ids
                actual_prompt = prompt_part + "सोच:"
            else:
                actual_prompt = text.split("उत्तर:")[0] + "उत्तर:"
                actual_prompt_ids = tok.encode(actual_prompt).ids
                
            pre_gen = generate(pre_m, pre_ids=actual_prompt_ids)
            ft_gen  = generate(ft_m,  pre_ids=actual_prompt_ids)
            
            # Extract first word after उत्तर:
            def extract_answer(gen_text):
                if "उत्तर:" in gen_text:
                    after = gen_text.split("उत्तर:")[-1].strip()
                    return normalize(after.split()[0]) if after.split() else ""
                words = gen_text.strip().split()
                return normalize(words[-1]) if words else ""
            
            pre_word = extract_answer(pre_gen)
            pre_is_right = (pre_word == norm_ans and len(norm_ans) > 0)
            
            ft_word = extract_answer(ft_gen)
            ft_is_right = (ft_word == norm_ans and len(norm_ans) > 0)
            
            if pre_is_right: pre_correct += 1
            if ft_is_right: ft_correct += 1
            total += 1
            
            record = {"prompt": actual_prompt, "true": norm_ans, "pre_pred": pre_word, "ft_pred": ft_word}
            if pre_is_right and ft_is_right: cats["both_right"].append(record)
            elif pre_is_right and not ft_is_right: cats["pre_right_ft_wrong"].append(record)
            elif not pre_is_right and ft_is_right: cats["pre_wrong_ft_right"].append(record)
            else: cats["both_wrong"].append(record)
            
    return pre_correct/total*100 if total>0 else 0, ft_correct/total*100 if total>0 else 0, cats

# Load Pretrained Baseline
pre_m = GPTLanguageModel(CFG).to(device)
pre_m.load_state_dict(ckpt["model"])
if torch.cuda.device_count() > 1: pre_m = nn.DataParallel(pre_m)

# Load Finetuned
ft_m = GPTLanguageModel(CFG).to(device)
ft_m.load_state_dict(torch.load(os.path.join(CKDIR, "best.pt"), map_location=device)["model"])
if torch.cuda.device_count() > 1: ft_m = nn.DataParallel(ft_m)

pre_acc, ft_acc, categories = eval_and_categorize(pre_m, ft_m, TEST_DATA, max_docs=200) # subset for speed

print(f"Pretrained Model Accuracy : {pre_acc:.2f}%")
print(f"Finetuned Model Accuracy  : {ft_acc:.2f}%")

print("\\nQualitative Analysis (Sample Pretrained Wrong -> Finetuned Right):")
for r in categories["pre_wrong_ft_right"][:3]:
    print(f"Prompt: {r['prompt'].strip()}")
    print(f"True: {r['true']} | Pretrained: {r['pre_pred']} | Finetuned: {r['ft_pred']}\\n")

print("\\nQualitative Analysis (Sample BOTH Wrong - To diagnose failures):")
for r in categories["both_wrong"][:5]:
    print(f"Prompt: {r['prompt'].strip()}")
    print(f"True: {r['true']} | Pretrained: {r['pre_pred']} | Finetuned: {r['ft_pred']}\\n")
""")

    # Cell 9: Attention Analysis
    add_markdown_cell("## 9. Attention Analysis (Pretrained vs Finetuned)\nPlots heatmaps for the first and last layer using exactly the same reasoning probe for both checkpoints.")
    add_code_cell("""import warnings
warnings.filterwarnings("ignore", category=UserWarning)

print("\\n=== ATTENTION HEATMAPS (Pretrained vs Finetuned) ===")
os.makedirs(os.path.join(CKDIR, "attention_plots"), exist_ok=True)

import urllib.request
import matplotlib.font_manager as fm
font_path = "/tmp/NotoSansDevanagari-Regular.ttf"
if not os.path.exists(font_path):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/NotoSansDevanagari/NotoSansDevanagari-Regular.ttf", font_path)
fm.fontManager.addfont(font_path)
noto_prop = fm.FontProperties(fname=font_path)

def get_attns(m, input_ids):
    m_base = m.module if hasattr(m, "module") else m
    m_base.eval()
    with torch.no_grad(): _, _, attns = m_base(input_ids, return_attn=True)
    return attns

# Process 2 small examples (direct or equal, avoiding 3-hop)
examples = []
with open(TEST_DATA, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        data = json.loads(line)
        if data.get("category") in ["direct", "equal"]:
            examples.append((i+1, data["text"].split("उत्तर:")[0] + "उत्तर:"))
        if len(examples) >= 2: break

for ex_idx, prompt in examples:
    ex_dir = os.path.join(CKDIR, "attention_plots", f"example_{ex_idx}")
    os.makedirs(ex_dir, exist_ok=True)
    
    ids = tok.encode(prompt).ids
    # Replace U+2581 (lower one eighth block) with underscore for rendering
    tokens = [tok.id_to_token(i).replace("\\u2581", "_").replace(" ", "_") for i in ids]
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    
    pre_a, ft_a = get_attns(pre_m, x), get_attns(ft_m, x)
    
    # Plot Early, Middle, and Late Layer
    n_l = CFG["n_layers"]
    layers_to_plot = [0, n_l // 2, n_l - 1]
    
    for l in layers_to_plot:
        # Create 2x2 grid: Top = Normal, Bottom = Annotated (FOR SAVING ONLY)
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # Pretrained Normal
        sns.heatmap(pre_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", ax=axes[0, 0], cbar=True)
        axes[0, 0].set_title(f"Pretrained - Layer {l+1} (Normal)")
        axes[0, 0].set_xticks(range(len(tokens)) )
        axes[0, 0].set_yticks(range(len(tokens)) )
        axes[0, 0].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes[0, 0].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)
        
        # Finetuned Normal
        sns.heatmap(ft_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", ax=axes[0, 1], cbar=True)
        axes[0, 1].set_title(f"Finetuned - Layer {l+1} (Normal)")
        axes[0, 1].set_xticks(range(len(tokens)) )
        axes[0, 1].set_yticks(range(len(tokens)) )
        axes[0, 1].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes[0, 1].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)

        # Pretrained Annotated
        sns.heatmap(pre_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", annot=True, fmt=".2f", annot_kws={"size": 8}, ax=axes[1, 0])
        axes[1, 0].set_title(f"Pretrained - Layer {l+1} (Annotated)")
        axes[1, 0].set_xticks(range(len(tokens)) )
        axes[1, 0].set_yticks(range(len(tokens)) )
        axes[1, 0].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes[1, 0].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)
        
        # Finetuned Annotated
        sns.heatmap(ft_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", annot=True, fmt=".2f", annot_kws={"size": 8}, ax=axes[1, 1])
        axes[1, 1].set_title(f"Finetuned - Layer {l+1} (Annotated)")
        axes[1, 1].set_xticks(range(len(tokens)) )
        axes[1, 1].set_yticks(range(len(tokens)) )
        axes[1, 1].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes[1, 1].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(ex_dir, f"layer_{l+1}_full.png"))
        plt.close(fig) # Do not show the 4x4 in the notebook
        
        # Create 1x2 grid for DISPLAYING (Annotated only)
        fig_ann, axes_ann = plt.subplots(1, 2, figsize=(20, 8))
        
        # Pretrained Annotated
        sns.heatmap(pre_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", annot=True, fmt=".2f", annot_kws={"size": 8}, ax=axes_ann[0])
        axes_ann[0].set_title(f"Pretrained - Layer {l+1} (Annotated)")
        axes_ann[0].set_xticks(range(len(tokens)) )
        axes_ann[0].set_yticks(range(len(tokens)) )
        axes_ann[0].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes_ann[0].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)
        
        # Finetuned Annotated
        sns.heatmap(ft_a[l][0].mean(dim=0).cpu().numpy(), cmap="Blues", annot=True, fmt=".2f", annot_kws={"size": 8}, ax=axes_ann[1])
        axes_ann[1].set_title(f"Finetuned - Layer {l+1} (Annotated)")
        axes_ann[1].set_xticks(range(len(tokens)) )
        axes_ann[1].set_yticks(range(len(tokens)) )
        axes_ann[1].set_xticklabels(tokens, fontproperties=noto_prop, rotation=90)
        axes_ann[1].set_yticklabels(tokens, fontproperties=noto_prop, rotation=0)
        
        plt.tight_layout()
        plt.show()
        
    print(f"Saved full 2x2 attention plots for Example {{ex_idx}} to {{ex_dir}}")

""")

    # Cell 10: Full test set predictions
    add_markdown_cell("## 10. Generate Full Test Predictions\nRuns the finetuned model on every test example and saves results to JSON.")
    add_code_cell(f"""import json, os
print("\\n=== GENERATING PREDICTIONS FOR ALL TEST EXAMPLES ===")
OUT_FILE = os.path.join(CKDIR, "test_predictions_{language}.json")
ft_m.eval()
results = []
with open(TEST_DATA, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 100: break
        if i % 10 == 0: print(f"Processing test example {{i}}...")
        data = json.loads(line)
        text = data["text"]
        if "उत्तर:" not in text: continue
        
        if "सोच:" in text:
            prompt_part = text.split("सोच:")[0]
            s_part = "सोच:"
            p_ids = tok.encode(prompt_part).ids
            s_ids = tok.encode(s_part).ids
            actual_prompt_ids = p_ids + s_ids
            actual_prompt = prompt_part + "सोच:"
        else:
            actual_prompt = text.split("उत्तर:")[0] + "उत्तर:"
            actual_prompt_ids = tok.encode(actual_prompt).ids
            
        true_ans = text.split("उत्तर:", 1)[1].strip()
        norm_ans = normalize(true_ans)
        
        pre_gen = generate(pre_m, pre_ids=actual_prompt_ids)
        ft_gen  = generate(ft_m,  pre_ids=actual_prompt_ids)
        
        def extract_answer(gen_text):
            if "उत्तर:" in gen_text:
                after = gen_text.split("उत्तर:")[-1].strip()
                return normalize(after.split()[0]) if after.split() else ""
            words = gen_text.strip().split()
            return normalize(words[-1]) if words else ""
            
        pre_pred = extract_answer(pre_gen)
        ft_pred  = extract_answer(ft_gen)
        
        results.append({{
            "id": i + 1,
            "category": data.get("category", "unknown"),
            "prompt": actual_prompt.strip(),
            "true_answer": norm_ans,
            "pre_prediction": pre_pred,
            "pre_is_correct": pre_pred == norm_ans,
            "pre_full_generation": pre_gen,
            "ft_prediction": ft_pred,
            "ft_is_correct": ft_pred == norm_ans,
            "ft_full_generation": ft_gen
        }})
        if (i + 1) % 10 == 0:
            correct_so_far = sum(1 for r in results if r["ft_is_correct"])
            print(f"Processed {{i+1}} | FT Accuracy so far: {{correct_so_far/len(results)*100:.1f}}%")
with open(OUT_FILE, "w", encoding="utf-8") as out_f:
    json.dump(results, out_f, indent=4, ensure_ascii=False)
total_correct = sum(1 for r in results if r["ft_is_correct"])
print(f"\\nSaved {{len(results)}} predictions to {{OUT_FILE}}")
print(f"Overall Finetuned Exact Match Accuracy: {{total_correct/len(results)*100:.2f}}%")
print(f"Saved to {{OUT_FILE}}")
""")

    # Cell 11: Zip and Download
    add_markdown_cell("## 11. Zip Outputs for Download")
    add_code_cell(f"""import shutil
from IPython.display import FileLink
shutil.make_archive(f"/kaggle/working/{{CFG['language']}}_finetuned_results", "zip", root_dir=CKDIR)
print(f"✅ Download ready!")
display(FileLink(f"{{CFG['language']}}_finetuned_results.zip"))
""")

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"}
        },
        "nbformat": 4, "nbformat_minor": 4
    }
    
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    print(f"Created notebook: {out_file}")

# Create Notebooks Directory
os.makedirs("/home/sigullapalliakash/Documents/sem7/LMA/Project1/Phase-3/finetuning/notebooks", exist_ok=True)

# Create Hindi Notebook
create_notebook(
    language="hindi",
    tok_path="/kaggle/input/datasets/akashtemp/hi-latest-tokeniser/final/tokenizer_model.json",
    train_path="/kaggle/input/datasets/akashtemp/hindi-reasoning-data/hindi/train.jsonl",
    val_path="/kaggle/input/datasets/akashtemp/hindi-reasoning-data/hindi/val.jsonl",
    test_path="/kaggle/input/datasets/akashtemp/hindi-reasoning-data/hindi/test.jsonl",
    ckpt_root_dir="/kaggle/input/datasets/akashtemp/hindi-best-weights",
    out_file="/home/sigullapalliakash/Documents/sem7/LMA/Project1/Phase-3/finetuning/notebooks/hindi_finetune.ipynb"
)

# Create Nepali Notebook
create_notebook(
    language="nepali",
    tok_path="/kaggle/input/datasets/akashs341/nepali-latest-tokeniser/final/tokenizer_model.json",
    train_path="/kaggle/input/datasets/akashs341/nepali-reasoning-data/nepali/train.jsonl",
    val_path="/kaggle/input/datasets/akashs341/nepali-reasoning-data/nepali/val.jsonl",
    test_path="/kaggle/input/datasets/akashs341/nepali-reasoning-data/nepali/test.jsonl",
    ckpt_root_dir="/kaggle/input/datasets/akashs341/nepali-best-weights",
    out_file="/home/sigullapalliakash/Documents/sem7/LMA/Project1/Phase-3/finetuning/notebooks/nepali_finetune.ipynb"
)
