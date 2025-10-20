from pdf_loader import process_all_padfs,split_document
import os
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List


def load_embedding_model(model_name: str = 'all-MiniLM-L6-v2' ) -> SentenceTransformer:
    """
    Load the SentenceTransformer embedding model.

    Args:
        model_name: HuggingFace model name for sentence embeddings.

    Returns:
        Loaded SentenceTransformer model.
    """
    try:
        print(f"Loading embedding model: {model_name}")
        model = SentenceTransformer(model_name)
        print(f"Model loaded successfully. Embedding dimension: {model.get_sentence_embedding_dimension()}")
        return model
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        raise
    
def generate_embeddings(model: SentenceTransformer ,texts: List[str])-> np.ndarray:
    """
    Generate embeddings for a list of texts using the given model.

    Args:
        model: Loaded SentenceTransformer model.
        texts: List of text strings to embed.

    Returns:
        numpy.ndarray: Embeddings with shape (len(texts), embedding_dim)
    """
    if not model:
        raise ValueError("Model is not loaded")

    print(f"Generating the embeddings for {len(texts)} texts")
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Generated embeddings with shape: {embeddings.shape}")
    return embeddings


if __name__ == "__main__":
    """Testing the Embedding work flow"""
    print(f"Loading and Processing the PDF.")
    all_pdf_documents = process_all_padfs("../data")
    chunks = split_document(all_pdf_documents)
    
    print("\n📘 Example chunk preview:")
    print(chunks[0].page_content[:300])
    print("\n Loading embedding model and generating embeddings...")
    model = load_embedding_model()
    texts = [chunk.page_content for chunk in chunks[:5]]  # just first 5 chunks for testing
    embeddings = generate_embeddings(model, texts)

    print(f"\n Embedding generation complete. Shape: {embeddings.shape}")

        