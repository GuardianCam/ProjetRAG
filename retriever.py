import re
import unicodedata

from rank_bm25 import BM25Okapi

STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "au", "aux", "en", "est",
    "il", "y", "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "ce", "cet", "cette",
    "ces", "je", "tu", "on", "nous", "vous", "pour", "par", "sur", "dans", "avec", "mon", "ma",
    "mes", "puis", "peut", "comment", "combien", "ai", "ya",
}


def tokenize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))   # enlève les accents
    return [t for t in re.findall(r"\w+", text) if len(t) > 1 and t not in STOPWORDS]


class Retriever:
    """Recherche vectorielle, BM25 (mots-clés) ou hybride (fusion RRF des deux)."""

    def __init__(self, model, collection):
        self.model = model
        self.collection = collection
        data = collection.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.pos = {id_: i for i, id_ in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])

    def vector_ids(self, question, n):
        emb = self.model.encode([question], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=emb, n_results=min(n, len(self.ids)))
        return res["ids"][0]

    def bm25_ids(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.ids[i] for i in order if scores[i] > 0]

    def hybrid_ids(self, question, n, rrf_k=60):
        scores = {}
        for ranking in (self.vector_ids(question, n), self.bm25_ids(question, n)):
            for rank, id_ in enumerate(ranking):
                scores[id_] = scores.get(id_, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)

    def retrieve(self, question, k=5, mode="hybrid"):
        n = max(3 * k, 20)
        search = {"vector": self.vector_ids, "bm25": self.bm25_ids, "hybrid": self.hybrid_ids}[mode]
        ids = search(question, n)[:k]
        return [self.docs[self.pos[i]] for i in ids], [self.metas[self.pos[i]] for i in ids]
