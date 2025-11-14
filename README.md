# AmbedkarGPT-Intern-Task

Kalpit Pvt Ltd, UK – AI Intern Hiring: Assignment 1  
Phase 1 – Core Skills Evaluation – Building a Functional Prototype

This repository contains a simple **command-line Q&A system** that:

1. Loads a short speech by Dr. B. R. Ambedkar (`speech.txt`).
2. Splits the text into manageable chunks.
3. Creates embeddings using **HuggingFaceEmbeddings** (`sentence-transformers/all-MiniLM-L6-v2`).
4. Stores them in a local **ChromaDB** vector store.
5. Retrieves relevant chunks for a user’s question.
6. Uses **Ollama (Mistral 7B)** as the LLM to generate answers based **only** on the speech.

---

## Tech Stack

- **Language:** Python 3.8+
- **Framework:** LangChain
- **Vector Store:** ChromaDB (local)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings`
- **LLM:** Ollama with `mistral` model
- **Interface:** Command-line (CLI)

---

## 1. Setup Instructions

### 1.1. Clone the repository

```bash
git clone https://github.com/Devgokha/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
