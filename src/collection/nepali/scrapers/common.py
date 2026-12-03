import os
import gzip
import json
import time
import sqlite3
import random
import requests

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (research corpus builder; contact: you@example.com)"
}

DOCS_PER_CHUNK = 2000          # keep chunk sizes consistent with your other sources
REQUEST_TIMEOUT = 20
RETRY_ATTEMPTS = 3
MIN_DELAY_SEC = 1.0            # politeness floor between requests to the same host
MAX_DELAY_SEC = 2.5


def get_session():
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    return s


def polite_sleep():
    time.sleep(random.uniform(MIN_DELAY_SEC, MAX_DELAY_SEC))


def fetch(session, url, **kwargs):
    """GET with retries + politeness. Returns response or None on repeated failure."""
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, **kwargs)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return None
            # 429 / 5xx -> back off harder and retry
            time.sleep(2 ** attempt)
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


class SeenUrlStore:
    """SQLite-backed URL checkpoint so reruns skip already-fetched pages."""

    def __init__(self, db_path):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("CREATE TABLE IF NOT EXISTS seen (url TEXT PRIMARY KEY, chunk INTEGER);")
        self.conn.commit()

    def is_seen(self, url):
        cur = self.conn.execute("SELECT 1 FROM seen WHERE url = ?", (url,))
        return cur.fetchone() is not None

    def mark_seen(self, url, chunk_idx):
        self.conn.execute("INSERT OR IGNORE INTO seen (url, chunk) VALUES (?, ?)", (url, chunk_idx))
        self.conn.commit()

    def close(self):
        self.conn.close()


class ChunkWriter:
    """
    Buffers records and flushes to chunk_XXXX.jsonl.gz every DOCS_PER_CHUNK
    docs. Resumes from the highest existing chunk index on disk, so partial
    runs never overwrite completed chunks.
    """

    def __init__(self, out_dir, docs_per_chunk=DOCS_PER_CHUNK):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.docs_per_chunk = docs_per_chunk
        self.buffer = []
        self.chunk_idx = self._next_chunk_idx()

    def _next_chunk_idx(self):
        existing = [f for f in os.listdir(self.out_dir) if f.startswith("chunk_") and f.endswith(".jsonl.gz")]
        if not existing:
            return 0
        nums = [int(f.split("_")[1].split(".")[0]) for f in existing]
        return max(nums) + 1  # start fresh chunk after the last completed one

    def add(self, doc_id, text):
        self.buffer.append({"id": doc_id, "text": text})
        if len(self.buffer) >= self.docs_per_chunk:
            self.flush()
        return self.chunk_idx  # chunk this doc will land in (for URL checkpointing)

    def flush(self):
        if not self.buffer:
            return
        path = os.path.join(self.out_dir, f"chunk_{self.chunk_idx:04d}.jsonl.gz")
        tmp = path + ".tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for rec in self.buffer:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        print(f"  [WROTE] {path} ({len(self.buffer)} docs)")
        self.buffer = []
        self.chunk_idx += 1

    def close(self):
        self.flush()
