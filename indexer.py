import chromadb
from sentence_transformers import SentenceTransformer


def build_index(chunks, urls, embedding_model_name):
    model = SentenceTransformer(embedding_model_name)
    client = chromadb.Client()
    try:
        client.delete_collection("codeurs")
    except Exception:
        pass
    collection = client.create_collection("codeurs", metadata={"hnsw:space": "cosine"})
    embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False).tolist()
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"url": u} for u in urls],
        ids=[str(i) for i in range(len(chunks))],
    )
    return model, collection
