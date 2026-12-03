import os
import json
import gzip
import csv
import datetime
import subprocess
import mwparserfromhell
import xml.etree.ElementTree as ET

def update_csv(source_id, source_name, source_url, method, docs, chars, words, size, status):
    csv_path = "metadata/statistics/hindi/manual_collection.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    headers = ['source_id', 'source_name', 'manual_or_public', 'source_url', 'license', 'collection_method', 'collection_date', 'documents', 'characters', 'whitespace_words', 'bytes', 'status']
    
    if os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r['source_id'] != source_id:
                    rows.append(r)
                    
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    new_row = {
        'source_id': source_id,
        'source_name': source_name,
        'manual_or_public': 'manual',
        'source_url': source_url,
        'license': 'CC-BY-SA',
        'collection_method': method,
        'collection_date': today,
        'documents': docs,
        'characters': chars,
        'whitespace_words': words,
        'bytes': size,
        'status': status
    }
    rows.append(new_row)
    
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

def load_progress(source_id, out_dir):
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    if os.path.exists(progress_file):
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "documents": 0, "characters": 0, "whitespace_words": 0, "bytes": 0,
        "chunks": 0, "status": "collecting"
    }

def save_progress(source_id, out_dir, stats):
    progress_file = os.path.join(out_dir, f"{source_id}_progress.json")
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

def clean_wiki_text(text):
    try:
        wikicode = mwparserfromhell.parse(text)
        return wikicode.strip_code()
    except:
        return ""

def parse_wikimedia_dump(dump_url, source_id, source_name, out_dir, global_words_so_far, target_words):
    os.makedirs(out_dir, exist_ok=True)
    stats = load_progress(source_id, out_dir)
    if stats["status"] == "completed":
        print(f"{source_name} already completed.")
        return stats
        
    print(f"Starting {source_name}...")
    bz2_path = os.path.join(out_dir, "dump.xml.bz2")
    print(f"Downloading/Resuming {dump_url}...")
    subprocess.run(["wget", "-c", "-q", "-O", bz2_path, dump_url], check=True)
        
    WORDS_PER_CHUNK = 25_000_000
    current_chunk_idx = stats["chunks"]
    
    chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
    tmp_chunk_path = chunk_path + ".tmp"
    if os.path.exists(tmp_chunk_path): os.remove(tmp_chunk_path)
        
    chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
    current_chunk_words = 0
    
    # We will just parse from scratch if resumed, throwing away what we have? 
    # For a robust resume we'd need page ID tracking. We'll simplify and restart if not completed.
    if current_chunk_idx > 0:
        print("Warning: simple resume logic - this will restart parse but overwrite chunk 0 if it was interrupted.")
        
    stats = {"documents": 0, "characters": 0, "whitespace_words": 0, "bytes": 0, "chunks": 0, "status": "collecting"}
    current_chunk_idx = 0
    
    cmd = ["bzcat", bz2_path]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    
    context = ET.iterparse(proc.stdout, events=("start", "end"))
    
    ns = ''
    try:
        for event, elem in context:
            if event == 'start' and elem.tag.endswith('mediawiki'):
                m = re.match(r'\{.*\}', elem.tag)
                if m: ns = m.group(0)
                
            if event == 'end' and elem.tag == f"{ns}page":
                ns_elem = elem.find(f"{ns}ns")
                if ns_elem is not None:
                    valid_ns = (ns_elem.text == '0')
                    if 'wikisource' in source_id and ns_elem.text in ['0', '100', '102', '104', '106', '108', '112', '114', '250', '252']:
                        valid_ns = True
                    if valid_ns:
                        title = elem.find(f"{ns}title").text
                        rev = elem.find(f"{ns}revision")
                        if rev is not None:
                            text_elem = rev.find(f"{ns}text")
                            if text_elem is not None and text_elem.text:
                                clean_text = clean_wiki_text(text_elem.text)
                                clean_text = clean_text.strip()
                                if clean_text:
                                    words = len(clean_text.split())
                                    doc = {
                                        "text": clean_text,
                                        "meta": {"source": source_id, "title": title}
                                    }
                                    chunk_file.write(json.dumps(doc, ensure_ascii=False) + "\n")
                                    
                                    stats["documents"] += 1
                                    stats["characters"] += len(clean_text)
                                    stats["whitespace_words"] += words
                                    stats["bytes"] += len(clean_text.encode('utf-8'))
                                    current_chunk_words += words
                                    
                                    if current_chunk_words >= WORDS_PER_CHUNK:
                                        chunk_file.close()
                                        os.replace(tmp_chunk_path, chunk_path)
                                        stats["chunks"] += 1
                                        current_chunk_idx = stats["chunks"]
                                        chunk_path = os.path.join(out_dir, f"chunk_{current_chunk_idx:04d}.jsonl.gz")
                                        tmp_chunk_path = chunk_path + ".tmp"
                                        chunk_file = gzip.open(tmp_chunk_path, 'wt', encoding='utf-8')
                                        current_chunk_words = 0
                                        save_progress(source_id, out_dir, stats)
                                        update_csv(source_id, source_name, dump_url, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'collecting')
                                    
                                    if global_words_so_far + stats["whitespace_words"] >= target_words:
                                        print(f"Target of {target_words} words reached during {source_name}. Stopping.")
                                        break
                                        
                elem.clear()
                if global_words_so_far + stats["whitespace_words"] >= target_words:
                    break
    except Exception as e:
        print(f"Warning: XML parsing ended with exception: {e}")
            
    chunk_file.close()
    proc.wait()
    
    if current_chunk_words > 0:
        os.replace(tmp_chunk_path, chunk_path)
        stats["chunks"] += 1
    elif os.path.exists(tmp_chunk_path):
        os.remove(tmp_chunk_path)
        
    stats["status"] = "completed"
    save_progress(source_id, out_dir, stats)
    update_csv(source_id, source_name, dump_url, 'xml_dump_parse', stats["documents"], stats["characters"], stats["whitespace_words"], stats["bytes"], 'completed')
    
    print(f"Finished {source_name}: {stats['whitespace_words']} words.")
    
    # Optionally delete bz2 to save space
    if os.path.exists(bz2_path): os.remove(bz2_path)
    return stats

if __name__ == "__main__":
    import re
    # To use mwparserfromhell, ensure it's installed or install it
    subprocess.run(["pip", "install", "mwparserfromhell"], check=True)
    
    dumps = [
        ("https://dumps.wikimedia.org/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2", "hi_wikipedia", "Hindi Wikipedia"),
        ("https://dumps.wikimedia.org/hiwikisource/latest/hiwikisource-latest-pages-articles.xml.bz2", "hi_wikisource", "Hindi Wikisource"),
        ("https://dumps.wikimedia.org/hiwikibooks/latest/hiwikibooks-latest-pages-articles.xml.bz2", "hi_wikibooks", "Hindi Wikibooks"),
        ("https://dumps.wikimedia.org/hiwikiquote/latest/hiwikiquote-latest-pages-articles.xml.bz2", "hi_wikiquote", "Hindi Wikiquote"),
        ("https://dumps.wikimedia.org/hiwiktionary/latest/hiwiktionary-latest-pages-articles.xml.bz2", "hi_wiktionary", "Hindi Wiktionary")
    ]
    
    total_manual_words = 0
    target_manual_words = 150_000_000
    
    for url, sid, name in dumps:
        if total_manual_words >= target_manual_words:
            print(f"Target of {target_manual_words} words reached. Stopping manual collection.")
            break
            
        out_dir = f"data/hindi/raw/manual/{sid}"
        stats = parse_wikimedia_dump(url, sid, name, out_dir, total_manual_words, target_manual_words)
        total_manual_words += stats["whitespace_words"]
        print(f"Total manual words so far: {total_manual_words}")
        
    # If not enough, we need more sources!
    if total_manual_words < target_manual_words:
        print(f"Warning: Only collected {total_manual_words} manual words from Wikimedia dumps. Need {target_manual_words}. More sources required.")
