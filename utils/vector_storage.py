
import os
import uuid
import numpy as np
import chromadb
from typing import List, Any


def initialize_vector_store(
    collection_name: str = "pdf_documents",
    persist_directory: str = "../data/vector_store"
):
    """
    Initialize a persistent ChromaDB vector store and return the client + collection.

    Args:
        collection_name: Name of the ChromaDB collection.
        persist_directory: Directory path for saving persistent vector data.

    Returns:
        tuple: (client, collection)
    """
    try:
        os.makedirs(persist_directory, exist_ok=True)
        client = chromadb.PersistentClient(path=persist_directory)

        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PDF document embeddings for RAG"}
        )

        print(f"Vector store initialized. Collection: {collection_name}")
        print(f"Existing documents in collection: {collection.count()}")
        return client, collection

    except Exception as e:
        print(f"Error initializing vector store: {e}")
        raise


def add_documents_to_store(collection, documents: List[Any], embeddings: np.ndarray):
    """
    Add document chunks and their embeddings to a ChromaDB collection.

    Args:
        collection: ChromaDB collection object.
        documents: List of LangChain Document objects.
        embeddings: Corresponding numpy array of embeddings.
    """
    if len(documents) != len(embeddings):
        raise ValueError("Number of documents must match number of embeddings")

    print(f"Adding {len(documents)} documents to vector store...")

    ids = []
    metadatas = []
    docs_text = []
    embeddings_list = []

    for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
        doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
        ids.append(doc_id)

        metadata = dict(doc.metadata)
        metadata['doc_index'] = i
        metadata['content_length'] = len(doc.page_content)
        metadatas.append(metadata)

        docs_text.append(doc.page_content)
        embeddings_list.append(embedding.tolist())

    try:
        collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=docs_text
        )
        print(f"Successfully added {len(documents)} documents to vector store")
        print(f"Total documents in collection: {collection.count()}")
    except Exception as e:
        print(f"Error adding documents to vector store: {e}")
        raise
