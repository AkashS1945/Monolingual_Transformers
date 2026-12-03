"""
Template-based generator for Hindi comparative/transitive reasoning.

Design decisions:
  - Template-based generation with multiple natural Hindi paraphrase frames.
  - Ground-truth answers are computed deterministically from the generated reasoning chain.
    (The chain is explicitly constructed as A > B > C > ..., so the answer is known by construction.)
  - Disjoint entity name pools: train/val use TRAIN_VAL_NAMES; test uses TEST_NAMES.
    All relation types appear in both train and test splits.
  - Answer format: consistent marker "उत्तर: <answer>" for reproducible extraction.
  - Configurable: run in --pilot mode (100 examples) or --full mode (8K/1K/1K).

Reasoning categories:
  direct     : A is taller than B. Who is taller?          (1-hop, strict ordering)
  equal      : A and B are equally tall. What is the relation? → बराबर
  two_hop    : A > B, B > C. Who is smallest?              (2-hop transitive)
  three_hop  : A > B > C > D. Who is largest/smallest?     (3-hop transitive)

Usage:
  python3 generate_hindi_reasoning.py --mode pilot --seed 42
  python3 generate_hindi_reasoning.py --mode full  --seed 42
"""

import argparse
import json
import random
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Entity name pools  (DISJOINT between train/val and test)
# ---------------------------------------------------------------------------
TRAIN_VAL_NAMES = [
    "अगर", "अलग", "अवसर", "आइए", "आगमन", "आचरण", "आजकल", "आदत", "आदर", "आपस", "आयर", "आशीष", "आसन", "इकट", "इधर", "इमर", "उतर", "उधर", "उपकरण", "उपज", "उपर", "ऊपर", "एकदम", "एडम", "ओवर", "औरत", "कदम", "कपिल", "कबर", "कमर", "कमल", "कलक", "कलर", "कवर", "कविता", "किरण", "कृष्ण", "खनन", "गठन", "गीता", "गोपाल", "गौतम", "गौरव", "चमक", "जगत", "जगह", "जनरल", "जनस", "जमकर", "झलक"
]

TEST_NAMES = [
    "ठहर", "तरफ", "तरल", "तरह", "तारा", "दशक", "दिनेश", "दीपक", "धवन", "नगर", "नमक", "नरेश", "नवीन", "नेहा", "परम"
]

FEMININE_NAMES = {
    "सीता", "गीता", "प्रिया", "लक्ष्मी", "कविता", 
    "अनीता", "पूजा", "सुनीता", "नेहा", "मीनू", 
    "ललिता", "सुमन", "माया", "तारा", "शांति", 
    "जया", "मधु", "किरण", "सरला", "उमा", 
    "चंद्रा", "वीणा", "कमला", "शकुन", "पूनम", 
    "शिखा", "शालिनी", "हेमा", "रंजना", "निशा", "रीना", "अंजलि"
}


# ---------------------------------------------------------------------------
# 2. Relations: (relation_key, comparative_form, superlative_more, superlative_less)
# ---------------------------------------------------------------------------
# Each tuple: (key, "A is ___ than B", "most ___", "least ___")
RELATIONS = [
    ("tall",   "लंबा",     "सबसे लंबा",   "सबसे छोटा"),
    ("old",    "बड़ा",      "सबसे बड़ा",    "सबसे छोटा"),
    ("heavy",  "भारी",     "सबसे भारी",   "सबसे हल्का"),
    ("fast",   "तेज",      "सबसे तेज",    "सबसे धीमा"),
    ("rich",   "अमीर",     "सबसे अमीर",   "सबसे गरीब"),
]

# Relation-specific question phrasing
RELATION_Q = {
    "tall":  ("कौन सबसे लंबा है?", "कौन सबसे छोटा है?"),
    "old":   ("कौन सबसे बड़ा है?",  "कौन सबसे छोटा है?"),
    "heavy": ("कौन सबसे भारी है?", "कौन सबसे हल्का है?"),
    "fast":  ("कौन सबसे तेज है?",  "कौन सबसे धीमा है?"),
    "rich":  ("कौन सबसे अमीर है?", "कौन सबसे गरीब है?"),
}

# Direct comparison question (who is MORE — used for direct category)
RELATION_DIRECT_Q = {
    "tall":  "कौन ज़्यादा लंबा है?",
    "old":   "कौन ज़्यादा बड़ा है?",
    "heavy": "कौन ज़्यादा भारी है?",
    "fast":  "कौन ज़्यादा तेज है?",
    "rich":  "कौन ज़्यादा अमीर है?",
}

# Equality question — asks for the relationship between two entities.
# Phrased so that "बराबर" is a natural and unambiguous answer.
RELATION_EQUAL_Q = {
    "tall":  "दोनों की ऊंचाई में क्या संबंध है?",
    "old":   "दोनों की उम्र में क्या संबंध है?",
    "heavy": "दोनों के वज़न में क्या संबंध है?",
    "fast":  "दोनों की रफ़्तार में क्या संबंध है?",
    "rich":  "दोनों की दौलत में क्या संबंध है?",
}

# Equal answer token
EQUAL_TOKEN = "बराबर"

# Per-relation noun forms used in equal frames (to avoid bad string concatenation)
RELATION_NOUN = {
    "tall":  "ऊंचाई",
    "old":   "उम्र",
    "heavy": "वज़न",
    "fast":  "रफ़्तार",
    "rich":  "दौलत",
}

# ---------------------------------------------------------------------------
# 3. Paraphrase frames
# ---------------------------------------------------------------------------
# Direct frames: callable(A, B, comp_adj) -> sentence
# Equal frames:  callable(A, B, noun) -> sentence   (noun = RELATION_NOUN[rel_key])

def get_adj(subject, adj):
    if subject in FEMININE_NAMES:
        if adj == "लंबा": return "लंबी"
        if adj == "बड़ा": return "बड़ी"
    return adj

DIRECT_FRAMES = [
    lambda A, B, adj: f"{A} {B} से {get_adj(A, adj)} है।",
    lambda A, B, adj: f"{A} की तुलना में {B} कम {get_adj(B, adj)} है।",
    lambda A, B, adj: f"{B} से {A} अधिक {get_adj(A, adj)} है।",
    lambda A, B, adj: f"{A}, {B} के मुकाबले ज़्यादा {get_adj(A, adj)} है।",
]

EQUAL_FRAMES = [
    lambda A, B, noun: f"{A} और {B} {'का' if noun == 'वज़न' else 'की'} {noun} बराबर है।",
    lambda A, B, noun: f"{A} {'का' if noun == 'वज़न' else 'की'} {noun} {B} के बराबर है।",
    lambda A, B, noun: f"{B} और {A} में कोई फ़र्क नहीं — दोनों {'का' if noun == 'वज़न' else 'की'} {noun} {'एक जैसा है' if noun == 'वज़न' else 'एक जैसी है'}।",
]

# Answer marker used throughout — kept consistent for reproducible extraction
ANSWER_MARKER = "उत्तर:"


# ---------------------------------------------------------------------------
# 4. Example builders
# ---------------------------------------------------------------------------

def build_direct(names, rel_key, rng):
    """One-hop direct comparison: A > B or A = B. Returns (text, answer)."""
    A, B = rng.sample(names, 2)
    comp_adj = dict(zip([r[0] for r in RELATIONS], [r[1] for r in RELATIONS]))[rel_key]
    sup_more, sup_less = RELATION_Q[rel_key]
    direct_q = RELATION_DIRECT_Q[rel_key]

    frame = rng.choice(DIRECT_FRAMES)
    premise = frame(A, B, comp_adj)                       # A > B
    question = direct_q
    answer = A
    text = f"{premise} {question} {ANSWER_MARKER} {answer}"
    return text, answer


def build_equal(names, rel_key, rng):
    """Equal case: A = B.
    Uses a relation-specific equality question that explicitly asks for the
    relationship between the two entities, making 'बराबर' a natural answer.
    """
    A, B = rng.sample(names, 2)
    noun = RELATION_NOUN[rel_key]
    equal_q = RELATION_EQUAL_Q[rel_key]

    frame = rng.choice(EQUAL_FRAMES)
    premise = frame(A, B, noun)
    answer = EQUAL_TOKEN
    text = f"{premise} {equal_q} {ANSWER_MARKER} {answer}"
    return text, answer


def build_two_hop(names, rel_key, rng):
    """Two-hop: A > B, B > C → who is largest? who is smallest?
    Includes a chain-of-thought (सोच:) step so the model learns to order entities explicitly."""
    A, B, C = rng.sample(names, 3)
    rel_dict = {r[0]: r for r in RELATIONS}
    comp_adj = rel_dict[rel_key][1]
    sup_more  = rel_dict[rel_key][2]
    sup_less  = rel_dict[rel_key][3]
    sup_q_more, sup_q_less = RELATION_Q[rel_key]

    frame1 = rng.choice(DIRECT_FRAMES)
    frame2 = rng.choice(DIRECT_FRAMES)
    premise1 = frame1(A, B, comp_adj)   # A > B
    premise2 = frame2(B, C, comp_adj)   # B > C

    ask_largest = rng.random() < 0.5
    question = sup_q_more if ask_largest else sup_q_less
    answer = A if ask_largest else C
    cot = f"सोच: {A} > {B} और {B} > {C}, इसलिए {A} > {C}। अतः {sup_more if ask_largest else sup_less} {answer} है।"
    text = f"{premise1} {premise2} {question} {cot} {ANSWER_MARKER} {answer}"
    return text, answer


def build_three_hop(names, rel_key, rng):
    """Three-hop: A > B > C > D → who is largest? who is smallest?
    Includes a chain-of-thought (सोच:) step so the model learns to order entities explicitly."""
    A, B, C, D = rng.sample(names, 4)
    rel_dict = {r[0]: r for r in RELATIONS}
    comp_adj = rel_dict[rel_key][1]
    sup_more  = rel_dict[rel_key][2]
    sup_less  = rel_dict[rel_key][3]
    sup_q_more, sup_q_less = RELATION_Q[rel_key]

    frames = [rng.choice(DIRECT_FRAMES) for _ in range(3)]
    premise1 = frames[0](A, B, comp_adj)
    premise2 = frames[1](B, C, comp_adj)
    premise3 = frames[2](C, D, comp_adj)

    ask_largest = rng.random() < 0.5
    question = sup_q_more if ask_largest else sup_q_less
    answer = A if ask_largest else D
    cot = f"सोच: {A} > {B} और {B} > {C}, इसलिए {A} > {C}। {C} > {D}, इसलिए {A} > {D}। अतः {sup_more if ask_largest else sup_less} {answer} है।"
    text = f"{premise1} {premise2} {premise3} {question} {cot} {ANSWER_MARKER} {answer}"
    return text, answer


# ---------------------------------------------------------------------------
# 5. Generate a dataset split
# ---------------------------------------------------------------------------
CATEGORY_BUILDERS = {
    "direct":    build_direct,
    "equal":     build_equal,
    "two_hop":   build_two_hop,
    "three_hop": build_three_hop,
}

# Target distribution across categories (approximate)
CATEGORY_WEIGHTS = {
    "direct":    0.25,
    "equal":     0.15,
    "two_hop":   0.35,
    "three_hop": 0.25,
}


def generate_split(n, names, rng):
    """Generate n examples from the given name pool, ensuring no exact text duplicates."""
    records = []
    seen = set()
    counts = {cat: max(1, int(n * w)) for cat, w in CATEGORY_WEIGHTS.items()}
    # Fix rounding to hit exactly n
    diff = n - sum(counts.values())
    counts["two_hop"] += diff

    for cat, count in counts.items():
        builder = CATEGORY_BUILDERS[cat]
        added = 0
        while added < count:
            rel_key = rng.choice([r[0] for r in RELATIONS])
            text, answer = builder(names, rel_key, rng)
            if text not in seen:
                seen.add(text)
                records.append({
                    "text":     text,
                    "answer":   answer,
                    "category": cat,
                    "language": "hindi",
                })
                added += 1

    rng.shuffle(records)
    return records


def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):,} examples → {path}")


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot",
                        help="pilot = 100 examples (for manual inspection); full = 8K/1K/1K")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "hindi"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "pilot":
        print("\n[PILOT MODE] Generating 100 examples from TRAIN name pool for manual inspection.")
        records = generate_split(100, TRAIN_VAL_NAMES, rng)
        write_jsonl(records, out / "pilot.jsonl")
        print("\nSample (first 5 examples):")
        for r in records[:5]:
            print(f"  [{r['category']}] {r['text']}")
        print("\nManually inspect pilot.jsonl before running --mode full.")

    elif args.mode == "full":
        print("\n[FULL MODE] Generating 8K train / 1K val / 1K test.")

        # Train + Val: use TRAIN_VAL_NAMES
        all_train_val = generate_split(9000, TRAIN_VAL_NAMES, rng)
        train_records = all_train_val[:8000]
        val_records   = all_train_val[8000:]

        # Test: use TEST_NAMES (disjoint from train/val)
        test_records = generate_split(1000, TEST_NAMES, rng)

        write_jsonl(train_records, out / "train.jsonl")
        write_jsonl(val_records,   out / "val.jsonl")
        write_jsonl(test_records,  out / "test.jsonl")

        # Print distribution stats
        print("\n--- Category distribution (train) ---")
        from collections import Counter
        c = Counter(r["category"] for r in train_records)
        for cat, n in sorted(c.items()):
            print(f"  {cat:12s}: {n:5d}  ({100*n/len(train_records):.1f}%)")

        print("\nEntity disjointness: TRAIN/VAL use TRAIN_VAL_NAMES, TEST uses TEST_NAMES.")
        print("All relation types present in all splits.")

    print("\nDone.")


if __name__ == "__main__":
    main()
