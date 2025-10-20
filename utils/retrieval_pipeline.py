from typing import List, Dict, Any
import numpy as np
from vector_storage import initialize_vector_store
from embedding import load_embedding_model


def load_vector_store(collection_name: str = "pdf_documents", persist_directory: str = "../data/vector_store"):
    """
    Load the persistent vector store collection.
    """
    _, collection = initialize_vector_store(collection_name=collection_name, persist_directory=persist_directory)
    return collection


def load_embedding_model_for_retrieval(model_name: str = "all-MiniLM-L6-v2"):
    """
    Load the embedding model for query encoding.
    """
    return load_embedding_model(model_name=model_name)


def retrieve_documents(
    collection,
    embedding_model,
    query: str,
    top_k: int = 5,
    score_threshold: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant documents for a query using a vector store and embedding model.

    Args:
        collection: ChromaDB collection object.
        embedding_model: SentenceTransformer model used for encoding queries.
        query: The search query string.
        top_k: Number of top results to return.
        score_threshold: Minimum similarity score to include a document.

    Returns:
        List of dictionaries containing retrieved documents and metadata.
    """
    print(f"\n🔍 Retrieving documents for query: '{query}'")
    print(f"Top K: {top_k}, Score threshold: {score_threshold}")

    # Step 1: Encode the query
    query_embedding = embedding_model.encode([query], show_progress_bar=False)[0]

    # Step 2: Search in vector store
    try:
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        retrieved_docs = []

        # Step 3: Process results
        if results['documents'] and results['documents'][0]:
            documents = results['documents'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]
            ids = results['ids'][0]

            for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                similarity_score = 1 - distance  # Convert distance to similarity (cosine distance)
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'content': document,
                        'metadata': metadata,
                        'similarity_score': similarity_score,
                        'distance': distance,
                        'rank': i + 1
                    })

            print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
        else:
            print("No documents found")

        return retrieved_docs

    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []


def pretty_print_results(results: List[Dict[str, Any]]):
    """
    Print the retrieved documents in a readable format.
    """
    for doc in results:
        print(f"\n--- Rank {doc['rank']} ---")
        print(f"Similarity Score: {doc['similarity_score']:.2f}")
        print(f"Source File: {doc['metadata'].get('sourse_file', 'Unknown')}")
        snippet = doc['content'][:300] + "..." if len(doc['content']) > 300 else doc['content']
        print(f"Content Snippet:\n{snippet}")


if __name__ == "__main__":
    # 1️ Load vector store
    collection = load_vector_store()

    # 2️ Load embedding model
    embedding_model = load_embedding_model_for_retrieval()

    # 3️ Example query
    query = "Who developed React JS and in which year?"

    # 4️ Retrieve documents
    results = retrieve_documents(collection, embedding_model, query, top_k=5, score_threshold=0.0)

    # 5️ Print retrieved results
    pretty_print_results(results)
