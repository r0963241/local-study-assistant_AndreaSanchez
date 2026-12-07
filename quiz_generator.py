

from pathlib import Path
from ask_lectures import vector_store, llm


def generate_quiz(topic, pdf_name, number_of_questions=5):

    results = vector_store.similarity_search(
        topic,
        k=10,
        filter={"source": pdf_name}
    )

    if not results:
        return f"No relevant content found in {pdf_name}."

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}, "
        f"Page: {doc.metadata.get('page')}\n"
        f"{doc.page_content}"
        for doc in results
    )

    prompt = f"""
You are a university-level quiz generator.

Create {number_of_questions} multiple-choice questions
about: {topic}

Use ONLY the lecture material below.

For each question:
- Give four answer options (A, B, C, D).
- Ensure only one answer is correct.
- Give the correct answer.
- Explain why it is correct.
- Mention the source PDF and page.

Do not use outside knowledge.
Do not invent information.
If there is insufficient information, say so.

LECTURE MATERIAL:
{context}
"""

    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":

    print("===== STUDY QUIZ GENERATOR =====")

    topic = input("What topic would you like to practise? ")

    pdf_name = input("Which PDF? (e.g. Machine learning.pdf): ").strip()

    if not pdf_name.lower().endswith(".pdf"):
        pdf_name += ".pdf"

    # Find the actual filename, ignoring capitalisation
    available_pdfs = {
        metadata["source"].lower(): metadata["source"]
        for metadata in vector_store.get().get("metadatas", [])
        if metadata and metadata.get("source")
    }

    pdf_name = available_pdfs.get(pdf_name.lower(), pdf_name)

    try:
        number = int(input("How many questions? (default 5): ") or "5")

        if number < 1 or number > 20:
            raise ValueError

    except ValueError:
        print("Please enter a number between 1 and 20.")

    else:
        quiz = generate_quiz(topic, pdf_name, number)

        print("\n===== YOUR QUIZ =====\n")
        print(quiz)
