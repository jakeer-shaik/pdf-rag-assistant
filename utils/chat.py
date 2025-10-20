
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from retrieval_pipeline import retrieve_documents
from embedding import load_embedding_model
from vector_storage import initialize_vector_store
from dotenv import load_dotenv
import os


# Loading the env
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

#Initialize the componengts
_,collection = initialize_vector_store()
embedding = load_embedding_model()

# Initialize the groq chat
llm = ChatGroq(model="llama-3.1-8b-instant",api_key=groq_api_key)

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
    retrieved_docs = retrieve_documents(
        collection=collection,
        embedding_model=embedding,
        query=query,
        top_k=top_k,
        score_threshold=score_threshold
    )

    if not retrieved_docs:
        return "⚠️ No relevant documents found."

    context = "\n\n".join([doc['content'] for doc in retrieved_docs])
    prompt = prompt_template.format(context=context, question=query)

    response = llm.invoke(prompt)
    return response.content.strip()

# Realtime Chat
def chat_loop():
    print("\n🤖 Groq RAG Chat Assistant (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye! See you soon.")
            break

        print("\nAssistant is thinking...\n")
        answer = generate_answer_groq(user_input)
        print(f"🧠 Assistant: {answer}\n")


if __name__ == "__main__":
    chat_loop()
