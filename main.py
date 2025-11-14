import os
os.environ["ANONYMIZED_TELEMETRY"] = "false"
import sys
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA




# ---------- Constants ----------
BASE_DIR = Path(__file__).resolve().parent
SPEECH_PATH = BASE_DIR / "speech.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"


def build_vector_store():
    """
    1. Load speech.txt
    2. Split into chunks
    3. Create embeddings
    4. Store in Chroma (local)
    """
    if not SPEECH_PATH.exists():
        print(f"[ERROR] speech.txt not found at: {SPEECH_PATH}")
        sys.exit(1)

    print("[INFO] Loading speech.txt ...")
    loader = TextLoader(str(SPEECH_PATH), encoding="utf-8")
    documents = loader.load()

    print("[INFO] Splitting text into chunks ...")
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
    )
    split_docs = text_splitter.split_documents(documents)

    print("[INFO] Initializing Sentence-Transformers embeddings ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(f"[INFO] Building Chroma vector store at: {CHROMA_DIR}")
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    vectorstore.persist()
    print("[INFO] Vector store built and persisted successfully.")
    return vectorstore


def load_vector_store():
    """
    Load existing Chroma vector store from disk.
    """
    print(f"[INFO] Loading existing Chroma vector store from: {CHROMA_DIR}")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    return vectorstore


def get_vector_store(force_rebuild: bool = False):
    """
    Get a Chroma vector store, building it if necessary.
    """
    if force_rebuild or not CHROMA_DIR.exists():
        return build_vector_store()
    return load_vector_store()


def create_qa_chain(vectorstore):
    """
    Create a RetrievalQA chain using:
    - Retriever from Chroma
    - LLM: Ollama (Mistral 7B)
    """
    print("[INFO] Initializing Ollama LLM (mistral) ...")
    llm = Ollama(model="mistral")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    return qa_chain


def interactive_cli(qa_chain):
    """
    Simple command-line loop:
    - Ask user for a question
    - Retrieve context from Chroma
    - Generate answer using Mistral via Ollama
    """
    print("\n================ AmbedkarGPT (CLI) ================")
    print("Ask questions about the given Ambedkar speech.")
    print("Type 'exit', 'quit', or 'q' to end.\n")

    while True:
        try:
            user_query = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting. Goodbye!")
            break

        if user_query.lower() in {"exit", "quit", "q"}:
            print("[INFO] Exiting. Goodbye!")
            break

        if not user_query:
            continue

        print("\n[INFO] Thinking...\n")
        result = qa_chain.invoke({"query": user_query})


        answer = result.get("result", "").strip()
        sources = result.get("source_documents", [])

        print("Answer:")
        print(answer)
        print("\n--- Context used (source snippets) ---")
        for i, doc in enumerate(sources, start=1):
            snippet = doc.page_content.replace("\n", " ")
            print(f"[{i}] {snippet[:200]}{'...' if len(snippet) > 200 else ''}")
        print("======================================\n")


def parse_args():
    """
    Very simple argument parser: use `--rebuild` to force rebuilding vector DB.
    """
    force_rebuild = "--rebuild" in sys.argv
    return force_rebuild


def main():
    force_rebuild = parse_args()

    # 1. Get / build vector store
    vectorstore = get_vector_store(force_rebuild=force_rebuild)

    # 2. Create QA chain
    qa_chain = create_qa_chain(vectorstore)

    # 3. Start CLI
    interactive_cli(qa_chain)


if __name__ == "__main__":
    main()
