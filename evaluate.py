"""Évaluation : python evaluate.py

Pour chaque question de question.json :
  - recall@k du retrieval (la bonne page est-elle dans les k chunks retenus ?) pour vector / bm25 / hybrid
  - bout-en-bout : bonne URL + mots-clés attendus dans la réponse
  - hors_sujet : le RAG doit répondre "je n'ai pas trouvé" (url = None)
"""
import json
import unicodedata

from config import TOP_K
from rag import RAG

MODES = ["vector", "bm25", "hybrid"]


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def same_url(a, b):
    return a.rstrip("/") == b.rstrip("/")


def url_ok(url, expected):
    return url is not None and any(same_url(url, e) for e in expected)


def keywords_ok(reponse, q):
    r = norm(reponse)
    all_ok = all(norm(w) in r for w in q.get("mots_cles", []))
    one = q.get("un_parmi")
    one_ok = True if not one else any(norm(w) in r for w in one)
    return all_ok and one_ok


def main():
    questions = json.load(open("question.json", encoding="utf-8"))
    answerable = [q for q in questions if not q.get("hors_sujet")]
    rag = RAG()

    print(f"=== 1) Retrieval : recall@{TOP_K} sur {len(answerable)} questions ===")
    for mode in MODES:
        hits = 0
        for q in answerable:
            _, metas = rag.retriever.retrieve(q["question"], TOP_K, mode)
            hits += any(url_ok(m["url"], q["urls_attendues"]) for m in metas)
        print(f"  {mode:<8} {hits}/{len(answerable)}  ({100 * hits / len(answerable):.0f} %)")

    print("\n=== 2) Bout-en-bout (mode hybride) ===")
    details, score = [], 0
    for q in questions:
        res = rag.answer(q["question"])
        if q.get("hors_sujet"):
            u_ok = k_ok = None
            ok = res["url"] is None
        else:
            u_ok = url_ok(res["url"], q["urls_attendues"])
            k_ok = keywords_ok(res["reponse"], q)
            ok = u_ok and k_ok
        score += ok
        print(f"[{'OK' if ok else 'KO'}] {q['question']}")
        print(f"      -> {res['reponse'][:120]}")
        print(f"      -> {res['url']}   (url_ok={u_ok}, mots_cles_ok={k_ok})")
        details.append({**res, "url_ok": u_ok, "mots_cles_ok": k_ok, "ok": ok})

    print(f"\nScore global : {score}/{len(questions)}")
    json.dump(details, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Détails dans results.json")


if __name__ == "__main__":
    main()
