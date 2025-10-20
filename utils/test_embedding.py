from embedding import load_embedding_model,generate_embeddings


model = load_embedding_model("all-MiniLM-L6-v2")


texts = [
    "Python is a versatile programming language.",
    "LangChain helps developers build RAG applications efficiently."
]

embeddings = generate_embeddings(model,texts)
print("✅ Embedding generation successful!")
print("Embedding shape:", embeddings.shape)
