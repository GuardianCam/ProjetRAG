import json
import os
import sys

from config import (URL, EMBEDDING_MODEL, OLLAMA_URL, LLM_MODEL,
                    CHUNK_MIN, CHUNK_MAX, TOP_K, PAGES_CACHE)
from scraper import scrape_site
from chunker import build_chunks
from indexer import build_index
from retriever import Retriever
from generator import generate

NOT_FOUND = "Je n'ai pas trouvé cette information sur le site."


def _to_index(source, n):
    """Numéro d'extrait donné par le LLM -> index (ou None)."""
    if isinstance(source, list) and source:
        source = source[0]
    try:
        idx = int(source) - 1
    except (TypeError, ValueError):
        return None
    return idx if 0 <= idx < n else None


class RAG:
    def __init__(self, refresh=False):
        print("1. Scraping...")
        if os.path.exists(PAGES_CACHE) and not refresh:
            pages = json.load(open(PAGES_CACHE, encoding="utf-8"))
            print(f"   {len(pages)} pages lues dans {PAGES_CACHE} (--refresh pour re-scraper)")
        else:
            pages = scrape_site(URL)
            os.makedirs(os.path.dirname(PAGES_CACHE), exist_ok=True)
            json.dump(pages, open(PAGES_CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

        print("2. Chunking...")
        chunks, urls = build_chunks(pages, CHUNK_MIN, CHUNK_MAX)
        print(f"   {len(chunks)} chunks, {len(set(urls))} pages différentes")

        print("3. Indexation...")
        model, collection = build_index(chunks, urls, EMBEDDING_MODEL)
        self.retriever = Retriever(model, collection)
        print("   OK\n")

    def answer(self, question, mode="hybrid"):
        docs, metas = self.retriever.retrieve(question, TOP_K, mode)
        if not docs:
            return {"question": question, "reponse": NOT_FOUND, "url": None, "sources": []}

        out = generate(question, docs, metas, OLLAMA_URL, LLM_MODEL)
        reponse = out["reponse"] or NOT_FOUND
        url = None
        if "pas trouvé" not in reponse.lower():
            idx = _to_index(out["source"], len(docs))
            if idx is None:
                idx = 0                        # repli : meilleur chunk de la recherche
            url = metas[idx]["url"]            # URL issue des métadonnées, jamais du LLM

        sources = list(dict.fromkeys(m["url"] for m in metas))
        return {"question": question, "reponse": reponse, "url": url, "sources": sources}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rag = RAG(refresh="--refresh" in sys.argv)

    def ask(q):
        res = rag.answer(q)
        print(f"\nRéponse : {res['reponse']}")
        print(f"URL     : {res['url'] or '(aucune page pertinente)'}\n")

    if args:                                   # python rag.py "Combien coûte l'entrée ?"
        ask(" ".join(args))
        return
    print("Pose ta question (q pour quitter).")
    while True:
        q = input("Question > ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
