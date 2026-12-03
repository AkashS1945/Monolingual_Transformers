import os
import glob
import gzip
import json

out_dir = "chunk_samples"
os.makedirs(out_dir, exist_ok=True)

# Find all chunk files in data directory
chunk_files = glob.glob("data/**/*.jsonl.gz", recursive=True)

processed = 0
for filepath in sorted(chunk_files):
    # Only process files that look like chunk files
    if not os.path.basename(filepath).startswith("chunk_"):
        continue
        
    # Build output directory and filename based on path
    parts = filepath.split('/')
    if len(parts) >= 5:
        lang = parts[1]
        category = parts[3]
        source = parts[4]
        chunk_name = parts[-1].replace('.jsonl.gz', '.txt')
        target_dir = os.path.join(out_dir, lang, category, source)
        os.makedirs(target_dir, exist_ok=True)
        out_path = os.path.join(target_dir, chunk_name)
    else:
        out_name = filepath.replace('/', '_').replace('.jsonl.gz', '.txt')
        out_path = os.path.join(out_dir, out_name)
    
    words_collected = 0
    sample_text = []
    
    try:
        with gzip.open(filepath, 'rt', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                doc = json.loads(line)
                text = doc.get("text", "")
                words = text.split()
                
                if words_collected + len(words) > 1000:
                    needed = 1000 - words_collected
                    sample_text.append(" ".join(words[:needed]) + "... [TRUNCATED 1000 WORD LIMIT REACHED]")
                    words_collected += needed
                    break
                else:
                    sample_text.append(text)
                    words_collected += len(words)
                    
        with open(out_path, "w", encoding="utf-8") as out_f:
            out_f.write(f"Source File: {filepath}\n")
            out_f.write(f"Sample length: {words_collected} words\n")
            out_f.write("="*80 + "\n\n")
            out_f.write("\n\n---\n\n".join(sample_text))
            
        processed += 1
    except Exception as e:
        print(f"Failed to read {filepath}: {e}")

print(f"Successfully generated {processed} sample files in '{out_dir}/' directory.")
