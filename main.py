
from rag import build_knowledge_base, answer

PDF_PATH = "documents/company_policy.pdf"

def main():
    print("Document AI Assistant")
    print("------------------")

    # Build the knowledge base from the PDF
    build_knowledge_base(PDF_PATH)

    print("\nAsk questions about your document.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        response = answer(question)

        print("\nAI:", response)
        print("-" * 50)


if __name__ == "__main__":
    main()
