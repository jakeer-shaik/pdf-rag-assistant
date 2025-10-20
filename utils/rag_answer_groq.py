from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from retrieval_pipeline import retrieve_documents
from embedding import load_embedding_model
from vector_storage import initialize_vector_store
from dotenv import load_dotenv
import os

load_dotenv()


groq_api_key = os.getenv("GROQ_API_KEY")



# Initialize components

    
_, collection = initialize_vector_store()
embedding_model = load_embedding_model()

# Initialize Groq ChatModel
# Make sure you’ve set your GROQ API key:
# export GROQ_API_KEY="your_api_key_here"
llm = ChatGroq(model="llama-3.1-8b-instant",api_key=groq_api_key)

# ---------------------------
# Prompt Template
# ---------------------------
prompt_template = ChatPromptTemplate.from_template("""
You are an intelligent assistant. Use the context below to answer the question.

Context:
{context}

Question:
{question}

If the answer is not in the context, say "I couldn’t find that information in the provided documents."
""")

# Answer Generator Function
def generate_answer_groq(query: str, top_k: int = 5, score_threshold: float = 0.0):
    """
    Retrieves relevant chunks from the vector store and generates an answer using Groq ChatModel.
    """
    # Step 1: Retrieve top documents
    retrieved_docs = retrieve_documents(
        collection=collection,
        embedding_model=embedding_model,
        query=query,
        top_k=top_k,
        score_threshold=score_threshold
    )

    if not retrieved_docs:
        print("⚠️ No relevant documents found.")
        return "No relevant documents found."

    # Step 2: Prepare context
    context = "\n\n".join([doc['content'] for doc in retrieved_docs])

    # Step 3: Create final prompt
    prompt = prompt_template.format(context=context, question=query)

    # Step 4: Generate answer
    response = llm.invoke(prompt)
    answer = response.content

    print("\n Generated Answer:\n")
    print(answer)
    return answer



if __name__ == "__main__":
    query = "How can we make a component using the react js?"
    generate_answer_groq(query, top_k=5, score_threshold=0.0)