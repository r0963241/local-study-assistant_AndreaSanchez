
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage

PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma(
    collection_name="lecture_notes",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

llm = ChatOllama(model="qwen2.5:7b", temperature=0)


def ask_question(question):
    results = vector_store.similarity_search(question, k=4)

    if not results:
        return "I couldn't find relevant information in your lecture notes."

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}, "
        f"Page: {doc.metadata.get('page')}\n"
        f"{doc.page_content}"
        for doc in results
    )

    messages = [
        SystemMessage(content="""
You are a university study assistant.
Answer using the supplied lecture material.
If the answer is not present in the material,
say that you cannot find it in the uploaded notes.
Do not invent facts or citations.
Mention the source PDF and page numbers when relevant.
"""),
        HumanMessage(content=f"""
Lecture material:
{context}

Student question:
{question}
""")
    ]

    response = llm.invoke(messages)
    return response.content


if __name__ == "__main__":
    print("===== LECTURE STUDY ASSISTANT =====")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Your question: ")

        if question.lower() == "exit":
            break

        answer = ask_question(question)

        print("\nAssistant:")
        print(answer)
        print()
