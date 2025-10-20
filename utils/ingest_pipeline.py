



from embedding import generate_embeddings, load_embedding_model
from pdf_loader import process_all_padfs, split_document
from vector_storage import add_documents_to_store, initialize_vector_store


def run_ingestion_pipeline(pdf_directory = "../data"):
    """
    Complete pipeline: PDFs → Chunks → Embeddings → Vector Store
    """
    print("\n🚀 Starting ingestion pipeline...")
    
    # Step 1: Load PDFs and split into chunks
    all_pdf_documents = process_all_padfs(pdf_directory)
    chunks = split_document(all_pdf_documents)
    
    # Step 2: Load model and generate embeddings
    model = load_embedding_model()
    texts = [chunk.page_content for chunk in chunks]
    embeddings = generate_embeddings(model,texts)
    
     # Step 3: Initialize vector store and add documents
    _, collection = initialize_vector_store()
    add_documents_to_store(collection, chunks, embeddings)

    print("\n✅ Ingestion pipeline completed successfully!")
    

if __name__ == "__main__":
    run_ingestion_pipeline("../data")