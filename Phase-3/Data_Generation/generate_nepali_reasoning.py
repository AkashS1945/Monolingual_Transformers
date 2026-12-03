"""
Template-based generator for Nepali comparative/transitive reasoning.

Design decisions:
  - Template-based generation with multiple natural Nepali paraphrase frames.
  - Ground-truth answers are computed deterministically from the generated reasoning chain.
    (The chain is explicitly constructed as A > B > C > ..., so the answer is known by construction.)
  - Disjoint entity name pools: train/val use TRAIN_VAL_NAMES; test uses TEST_NAMES.
    All relation types appear in both train and test splits.
  - Answer format: consistent marker "उत्तर: <answer>" for reproducible extraction.
  - Configurable: --pilot mode (100 examples) or --full mode (8K/1K/1K).

Reasoning categories:
  direct     : A B भन्दा अग्लो छ। को अग्लो छ?         (1-hop, strict ordering)
  equal      : A र B को उचाइ बराबर छ। को अग्लो छ? → बराबर
  two_hop    : A > B, B > C. सबैभन्दा सानो को हो?  (2-hop transitive)
  three_hop  : A > B > C > D. सबैभन्दा ठूलो को हो?  (3-hop transitive)

Usage:
  python3 generate_nepali_reasoning.py --mode pilot --seed 42
  python3 generate_nepali_reasoning.py --mode full  --seed 42
"""

import argparse
import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Entity name pools  (DISJOINT between train/val and test)
# ---------------------------------------------------------------------------
TRAIN_VAL_NAMES = [
    "अछाम", "अनिल", "अमर", "अर्जुन", "अशोक", "आनन्द", "ईश्वर", "उत्तम", "ओम", "कञ्चनपुर", "कपिलवस्तु", "कमल", "कल्पना", "कविता", "काठमाण्डौ", "कान्ति", "किरण", "किशोर", "कृष्ण", "कैलाली", "गंगा", "गणेश", "गुरुङ", "गोपाल", "गोरखा", "गोविन्द", "चन्द्र", "जनकपुर", "जुम्ला", "ज्ञानेन्द्र", "डोल्पा", "तनहुँ", "तामाङ", "तारा", "तुलसी", "दाङ", "दिनेश", "दीपक", "दीपेन्द्र", "देव", "दैलेख", "धनगढी", "धरान", "धर्म", "नरेन्द्र", "नवीन", "नारायण", "निर्मला", "नेपाल", "नेपाली"
]

TEST_NAMES = [
    "पर्वत", "पाल्पा", "पोखरा", "प्रकाश", "बर्दिया", "बाँके", "बागलुङ", "बाबुराम", "बुटवल", "बैतडी", "भरत", "भरतपुर", "मगर", "मदन", "मनाङ"
]

# ---------------------------------------------------------------------------
# 2. Relations: (key, comparative_adj, q_most, q_least)
# ---------------------------------------------------------------------------
RELATIONS = [
    ("tall",   "अग्लो",    "सबैभन्दा अग्लो",   "सबैभन्दा होचो"),
    ("old",    "ठूलो",     "सबैभन्दा ठूलो",    "सबैभन्दा सानो"),
    ("heavy",  "गह्रौं",   "सबैभन्दा गह्रौं",  "सबैभन्दा हल्का"),
    ("fast",   "छिटो",    "सबैभन्दा छिटो",   "सबैभन्दा ढिलो"),
    ("rich",   "धनी",     "सबैभन्दा धनी",    "सबैभन्दा गरिब"),
]

# Superlative questions
RELATION_Q = {
    "tall":  ("सबैभन्दा अग्लो को हो?",  "सबैभन्दा होचो को हो?"),
    "old":   ("सबैभन्दा ठूलो को हो?",   "सबैभन्दा सानो को हो?"),
    "heavy": ("सबैभन्दा गह्रौं को हो?", "सबैभन्दा हल्का को हो?"),
    "fast":  ("सबैभन्दा छिटो को हो?",  "सबैभन्दा ढिलो को हो?"),
    "rich":  ("सबैभन्दा धनी को हो?",   "सबैभन्दा गरिब को हो?"),
}

# Direct comparison question
RELATION_DIRECT_Q = {
    "tall":  "को बढी अग्लो छ?",
    "old":   "को बढी ठूलो छ?",
    "heavy": "को बढी गह्रौं छ?",
    "fast":  "को बढी छिटो छ?",
    "rich":  "को बढी धनी छ?",
}

# Equality question — asks for the relationship between two entities.
# Phrased so that "बराबर" is a natural and unambiguous answer.
RELATION_EQUAL_Q = {
    "tall":  "दुवैको उचाइबीच के सम्बन्ध छ?",
    "old":   "दुवैको उमेरबीच के सम्बन्ध छ?",
    "heavy": "दुवैको तौलबीच के सम्बन्ध छ?",
    "fast":  "दुवैको गतिबीच के सम्बन्ध छ?",
    "rich":  "दुवैको सम्पत्तिबीच के सम्बन्ध छ?",
}

# Equal answer token
EQUAL_TOKEN = "बराबर"

# Per-relation noun forms for equal frames
RELATION_NOUN = {
    "tall":  "उचाइ",
    "old":   "उमेर",
    "heavy": "तौल",
    "fast":  "गति",
    "rich":  "सम्पत्ति",
}

# Answer marker
ANSWER_MARKER = "उत्तर:"

# ---------------------------------------------------------------------------
# 3. Paraphrase frames
# ---------------------------------------------------------------------------
# Direct frames: callable(A, B, comp_adj) -> sentence
# Equal frames:  callable(A, B, noun) -> sentence

DIRECT_FRAMES = [
    lambda A, B, adj: f"{A} {B} भन्दा {adj} छ।",
    lambda A, B, adj: f"{A}को तुलनामा {B} कम {adj} छ।",
    lambda A, B, adj: f"{B} भन्दा {A} बढी {adj} छ।",
    lambda A, B, adj: f"{A}, {B}को तुलनामा {adj} छ।",
]

EQUAL_FRAMES = [
    lambda A, B, noun: f"{A} र {B}को {noun} बराबर छ।",
    lambda A, B, noun: f"{A}को {noun} {B} सरह छ।",
    lambda A, B, noun: f"{B} र {A} मा कुनै फरक छैन — दुवैको {noun} उस्तै छ।",
]

# ---------------------------------------------------------------------------
# 4. Example builders
# ---------------------------------------------------------------------------

def _rel_dict():
    return {r[0]: r[1] for r in RELATIONS}


def build_direct(names, rel_key, rng):
    A, B = rng.sample(names, 2)
    comp_adj = _rel_dict()[rel_key]
    direct_q = RELATION_DIRECT_Q[rel_key]
    frame = rng.choice(DIRECT_FRAMES)
    premise = frame(A, B, comp_adj)
    answer = A
    text = f"{premise} {direct_q} {ANSWER_MARKER} {answer}"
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
    """Two-hop with chain-of-thought reasoning step."""
    A, B, C = rng.sample(names, 3)
    rel_full = {r[0]: r for r in RELATIONS}
    comp_adj  = rel_full[rel_key][1]
    sup_more  = rel_full[rel_key][2]
    sup_less  = rel_full[rel_key][3]
    sup_q_more, sup_q_less = RELATION_Q[rel_key]
    frame1 = rng.choice(DIRECT_FRAMES)
    frame2 = rng.choice(DIRECT_FRAMES)
    premise1 = frame1(A, B, comp_adj)   # A > B
    premise2 = frame2(B, C, comp_adj)   # B > C
    ask_largest = rng.random() < 0.5
    question = sup_q_more if ask_largest else sup_q_less
    answer = A if ask_largest else C
    cot = f"सोच: {A} > {B} र {B} > {C}, त्यसैले {A} > {C}। अतः {sup_more if ask_largest else sup_less} {answer} हो।"
    text = f"{premise1} {premise2} {question} {cot} {ANSWER_MARKER} {answer}"
    return text, answer


def build_three_hop(names, rel_key, rng):
    """Three-hop with chain-of-thought reasoning step."""
    A, B, C, D = rng.sample(names, 4)
    rel_full = {r[0]: r for r in RELATIONS}
    comp_adj  = rel_full[rel_key][1]
    sup_more  = rel_full[rel_key][2]
    sup_less  = rel_full[rel_key][3]
    sup_q_more, sup_q_less = RELATION_Q[rel_key]
    frames = [rng.choice(DIRECT_FRAMES) for _ in range(3)]
    premise1 = frames[0](A, B, comp_adj)   # A > B
    premise2 = frames[1](B, C, comp_adj)   # B > C
    premise3 = frames[2](C, D, comp_adj)   # C > D
    ask_largest = rng.random() < 0.5
    question = sup_q_more if ask_largest else sup_q_less
    answer = A if ask_largest else D
    cot = f"सोच: {A} > {B} र {B} > {C}, त्यसैले {A} > {C}। {C} > {D}, त्यसैले {A} > {D}। अतः {sup_more if ask_largest else sup_less} {answer} हो।"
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

CATEGORY_WEIGHTS = {
    "direct":    0.25,
    "equal":     0.15,
    "two_hop":   0.35,
    "three_hop": 0.25,
}


def generate_split(n, names, rng):
    records = []
    seen = set()
    counts = {cat: max(1, int(n * w)) for cat, w in CATEGORY_WEIGHTS.items()}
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
                    "language": "nepali",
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
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "nepali"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "pilot":
        print("\n[PILOT MODE] Generating 100 Nepali examples for manual inspection.")
        records = generate_split(100, TRAIN_VAL_NAMES, rng)
        write_jsonl(records, out / "pilot.jsonl")
        print("\nSample (first 5):")
        for r in records[:5]:
            print(f"  [{r['category']}] {r['text']}")
        print("\nManually inspect pilot.jsonl before running --mode full.")

    elif args.mode == "full":
        print("\n[FULL MODE] Generating 8K train / 1K val / 1K test (Nepali).")
        all_tv = generate_split(9000, TRAIN_VAL_NAMES, rng)
        train_records = all_tv[:8000]
        val_records   = all_tv[8000:]
        test_records  = generate_split(1000, TEST_NAMES, rng)

        write_jsonl(train_records, out / "train.jsonl")
        write_jsonl(val_records,   out / "val.jsonl")
        write_jsonl(test_records,  out / "test.jsonl")

        from collections import Counter
        print("\n--- Category distribution (train) ---")
        c = Counter(r["category"] for r in train_records)
        for cat, n in sorted(c.items()):
            print(f"  {cat:12s}: {n:5d}  ({100*n/len(train_records):.1f}%)")

        print("\nEntity disjointness: TRAIN/VAL use TRAIN_VAL_NAMES, TEST uses TEST_NAMES.")
        print("All relation types present in all splits.")

    print("\nDone.")


if __name__ == "__main__":
    main()
