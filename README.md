# RAG Codeurs en Seine 2026 (v2)

```
rag-codeurs-v2/
├── config.py       paramètres
├── scraper.py      crawl des pages /2026/... (menu de la page d'accueil)
├── chunker.py      découpage + contexte + dédoublonnage
├── indexer.py      embeddings + Chroma (cosinus)
├── retriever.py    vectoriel / BM25 / hybride
├── generator.py    LLM (Ollama) -> {"reponse", "source"}
├── rag.py          pipeline + boucle de questions
├── evaluate.py     recall@k + score bout-en-bout
└── question.json   jeu de test
```

    pip install -r requirements.txt
    ollama pull llama3.2:3b        # ou qwen2.5:7b
    python rag.py                  # mode interactif
    python rag.py "Comment venir en bus ?"
    python rag.py --refresh        # re-scraper le site
    python evaluate.py
