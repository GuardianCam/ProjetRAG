BASE_URL = "https://www.codeursenseine.com"
URL = f"{BASE_URL}/2026"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_URL = "http://localhost:11434/v1"
LLM_MODEL = "llama3.2:3b"  

# Ce modèle d'embeddings tronque à ~128 tokens (~500 caractères) :
# on garde donc des chunks courts.
CHUNK_MAX = 350
CHUNK_MIN = 20
TOP_K = 8

PAGES_CACHE = "data/pages.json"

# Les blocs identiques (ex : la liste des sponsors, répétée sur plusieurs pages)
# sont gardés une seule fois, sur la 1re page de cette liste où ils apparaissent.
# La page d'accueil passe toujours en dernier.
PAGE_PRIORITY = ["sponsors", "programme", "infos", "inscription"]
