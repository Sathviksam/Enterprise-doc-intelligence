"""Step 3: the embedding model (Hugging Face, runs locally, free)."""
from __future__ import annotations


def get_embeddings(model_name: str):
    """Load a sentence-transformers model through LangChain.

    The first call downloads the model from Hugging Face (about 90 MB for the
    default) and caches it. `normalize_embeddings` makes every vector length 1,
    so cosine similarity and dot product agree.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
