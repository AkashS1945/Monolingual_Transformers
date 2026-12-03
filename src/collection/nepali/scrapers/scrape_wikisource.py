import os
from common import get_session, fetch, polite_sleep, ChunkWriter, SeenUrlStore

API = "https://ne.wikisource.org/w/api.php"
OUT_DIR = "data/nepali/raw/manual/ne_wikisource"
CKPT_DB = "data/nepali/raw/manual/ne_wikisource/_seen_urls.sqlite"


def list_all_titles(session):
    """Yield every content-namespace (ns=0) page title, paginating with apcontinue."""
    params = {
        "action": "query", "list": "allpages", "apnamespace": 0,
        "aplimit": "500", "format": "json",
    }
    while True:
        resp = fetch(session, API, params=params)
        if resp is None:
            break
        data = resp.json()
        for page in data.get("query", {}).get("allpages", []):
            yield page["title"]
        cont = data.get("continue", {}).get("apcontinue")
        if not cont:
            break
        params["apcontinue"] = cont
        polite_sleep()


def fetch_plaintext(session, title):
    """Plain-text extract for one page via action=query&prop=extracts."""
    params = {
        "action": "query", "prop": "extracts", "explaintext": "1",
        "titles": title, "format": "json",
    }
    resp = fetch(session, API, params=params)
    if resp is None:
        return None
    pages = resp.json().get("query", {}).get("pages", {})
    for _, page in pages.items():
        text = page.get("extract", "")
        return text.strip() if text else None
    return None


def main():
    session = get_session()
    writer = ChunkWriter(OUT_DIR)
    seen = SeenUrlStore(CKPT_DB)

    n_new, n_skipped = 0, 0
    for title in list_all_titles(session):
        key = f"wikisource:{title}"
        if seen.is_seen(key):
            n_skipped += 1
            continue
        text = fetch_plaintext(session, title)
        polite_sleep()
        if not text or len(text.split()) < 20:
            seen.mark_seen(key, -1)   # mark done even if skipped, so we don't retry forever
            continue
        chunk_idx = writer.add(doc_id=f"ne_wikisource:{title}", text=text)
        seen.mark_seen(key, chunk_idx)
        n_new += 1
        if n_new % 200 == 0:
            print(f"  ... {n_new} new pages fetched, {n_skipped} skipped (already done)")

    writer.close()
    seen.close()
    print(f"Done. {n_new} new pages written, {n_skipped} already-done pages skipped.")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
