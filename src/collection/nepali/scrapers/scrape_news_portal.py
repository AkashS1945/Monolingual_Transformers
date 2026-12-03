import os
import argparse
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from common import get_session, fetch, polite_sleep, ChunkWriter, SeenUrlStore

SELECTORS = [
    {"tag": "div", "attrs": {"class": "post-content"}},
    {"tag": "div", "attrs": {"class": "content-wrapper"}},
    {"tag": "div", "attrs": {"class": "detail-content"}},
    {"tag": "div", "attrs": {"class": "article-content"}},
    {"tag": "article", "attrs": {}},
]


def discover_sitemap_urls(session, domain):
    candidates = ["/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml"]
    found = []
    for path in candidates:
        resp = fetch(session, urljoin(domain, path))
        if resp is not None and "xml" in resp.headers.get("Content-Type", ""):
            found.append(urljoin(domain, path))
    return found


def extract_urls_from_sitemap(session, sitemap_url, seen_sitemaps):
    if sitemap_url in seen_sitemaps:
        return
    seen_sitemaps.add(sitemap_url)
    resp = fetch(session, sitemap_url)
    if resp is None:
        return
    soup = BeautifulSoup(resp.content, "xml")

    # sitemap index -> recurse into child sitemaps
    for sm in soup.find_all("sitemap"):
        loc = sm.find("loc")
        if loc:
            polite_sleep()
            yield from extract_urls_from_sitemap(session, loc.text.strip(), seen_sitemaps)

    # plain sitemap -> yield article URLs
    for url_tag in soup.find_all("url"):
        loc = url_tag.find("loc")
        if loc:
            yield loc.text.strip()


def extract_article_text(session, article_url):
    resp = fetch(session, article_url)
    if resp is None:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")

    for sel in SELECTORS:
        container = soup.find(sel["tag"], attrs=sel["attrs"])
        if container:
            paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
            text = "\n".join(p for p in paragraphs if p)
            if len(text.split()) >= 30:
                return text
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, help="e.g. https://www.onlinekhabar.com")
    ap.add_argument("--name", required=True, help="short source name, e.g. onlinekhabar")
    ap.add_argument("--max-articles", type=int, default=None, help="cap for a test run")
    args = ap.parse_args()

    out_dir = f"data/nepali/raw/manual/{args.name}"
    ckpt_db = f"{out_dir}/_seen_urls.sqlite"

    session = get_session()
    writer = ChunkWriter(out_dir)
    seen = SeenUrlStore(ckpt_db)

    print(f"Discovering sitemaps for {args.domain} ...")
    sitemaps = discover_sitemap_urls(session, args.domain)
    if not sitemaps:
        print("No sitemap found at common paths")
        return
    print(f"Found sitemap(s): {sitemaps}")

    n_new, n_skipped, n_failed = 0, 0, 0
    seen_sitemaps = set()
    for sitemap_url in sitemaps:
        for article_url in extract_urls_from_sitemap(session, sitemap_url, seen_sitemaps):
            if args.max_articles and (n_new >= args.max_articles):
                break
            if seen.is_seen(article_url):
                n_skipped += 1
                continue
            text = extract_article_text(session, article_url)
            polite_sleep()
            if not text:
                n_failed += 1
                seen.mark_seen(article_url, -1)
                continue
            doc_id = f"{args.name}:{article_url}"
            chunk_idx = writer.add(doc_id=doc_id, text=text)
            seen.mark_seen(article_url, chunk_idx)
            n_new += 1
            if n_new % 100 == 0:
                print(f"  ... {n_new} new articles, {n_skipped} skipped, {n_failed} failed")

    writer.close()
    seen.close()
    print(f"\nDone. {n_new} new, {n_skipped} already done, {n_failed} failed/empty.")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
