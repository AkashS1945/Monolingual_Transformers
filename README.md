# Language Models and Agents (LMA) — End-to-End Project

This repository contains the full end-to-end pipeline for building, pretraining, and reasoning-finetuning a language model (LM) in Hindi (Model H) and Nepali (Model L). The project is divided into three phases:
1. **Phase 1**: Data Collection, Cleaning, and Tokenizer Training.
2. **Phase 2**: Base Model Architecture and Pretraining.
3. **Phase 3**: Synthetic Data Generation, Reasoning Finetuning, and Attention Analysis.

## Datasets & Resources

The raw data, cleaned data, and final Phase-3 models are hosted on Google Drive.

**🔗 [Phase 1 & 2 Google Drive (Datasets & Base Models)](https://drive.google.com/drive/folders/1q9t-os3ZeQPVk-aE73jANMEGEaXp4JdV?usp=sharing)**
- **Raw Data**: Scraped `jsonl.gz` chunks for Hindi and Nepali.
- **Cleaned Data**: Deduplicated `train.jsonl.gz`, `val.jsonl.gz`, and `test.jsonl.gz` splits.

**🔗 [Phase 3 Google Drive (Reasoning Models & Results)](https://drive.google.com/drive/folders/1rB1sUuO8R49y_ifh_3L_G_qKErQw80Z2?usp=sharing)**
- **Fine-Tuned Checkpoints**: The final `best.pt` models tuned on synthetic logic data.
- **Evaluation**: The JSON prediction outputs, training logs, and attention heatmaps.

## Repository Structure

- `Phase-2/` — Model architecture implementations and Kaggle notebooks for from-scratch pretraining.
- `Phase-3/` — Synthetic reasoning data generators, finetuning notebooks, and final project reports.
- `docs/` — Detailed methodology, scraping strategies, and Phase 1 & 2 project reports.
- `notebooks/` — The Kaggle Jupyter Notebooks used to process and split the Phase 1 data.
- `scripts/` — Automated scripts for cleaning data, chunk sampling, and validation.
- `src/collection/` — Web scrapers and Wikipedia XML parsers for dataset creation.
- `src/tokenizer/` — Grid-search scripts used to evaluate and train the tokenizers.
- `metadata/` — CSV ledgers and JSON files tracking chunk sizes and job progress.

## Setup & Execution (Reproduction Steps)

**1. Install Dependencies**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Train Tokenizers (Phase 1)**
Once the cleaned data is downloaded from the Google Drive and placed in `data/`, run the tokenizer training:
```bash
python src/tokenizer/train_tokenizers.py
```

**3. Base Model Pretraining (Phase 2)**
Pretraining requires GPU hardware. Upload the Jupyter notebooks in the `Phase-2/notebooks/` directory:
- `hindi-architecture.ipynb` (Model H)
- `nepali-architecture.ipynb` (Model L)
to Kaggle, attach the tokenizer and datasets, and "Run All" to train from scratch and output the pretrained `best.pt` checkpoints.

**4. Synthetic Reasoning Data Generation (Phase 3)**
To programmatically generate the 20,000 synthetic reasoning examples used for fine-tuning, run the following scripts locally:
```bash
cd Phase-3/generation/
python3 generate_hindi_reasoning.py --mode full --seed 42
python3 generate_nepali_reasoning.py --mode full --seed 42
cd ../../
```

**5. Reasoning Fine-Tuning (Phase 3)**
The fine-tuning notebooks are in `Phase-3/finetuning/notebooks/`:
- `hindi_finetune.ipynb`
- `nepali_finetune.ipynb`
Upload these to Kaggle, attach the Phase-2 pretrained checkpoint and the Phase-3 reasoning datasets, and "Run All" to output the final reasoning-capable checkpoints (`best.pt`), exact-match predictions, attention heatmaps, and loss logs.

