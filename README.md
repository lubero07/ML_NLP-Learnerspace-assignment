# Final Project: IITB Insti-Assist — A RAG-Powered AI Assistant for IIT Bombay 🤖

An interactive, production-ready Retrieval-Augmented Generation (RAG) chat application built to answer queries regarding IIT Bombay academic schedules and undergraduate rules using verified institutional documents.

The system enforces strict data boundaries: it answers questions **only** if the information is explicitly found within the provided PDFs, mitigating hallucinations completely.

---


## 🛠️ Project Tech Stack

| Component | Suggested Stack |
| :--- | :--- | 
| **Embeddings** | `sentence-transformers` (all-MiniLM-L6-v2) |
| **Vector DB** | FAISS (faiss cpu)|
| **LLM** | Google Gemini API |
| **UI** | Streamlit |
| **Doc parsing** | `Pypdf` | 
---

## Functions 

1. Data ingestion — collect few real source documents (PDFs, scraped web pages, or official text) relevant to the chosen scope <br>
2. Chunking + Embedding — split documents into retrievable chunks and embed them using any embedding model<br>
3. Vector search — store embeddings in a vector database/index and retrieve top-k relevant chunks per query<br>
4. LLM integration — call a cloud LLM (say Gemini or any accessible API) with retrieved context injected into the prompt<br>
5. Grounded answering — the assistant must refuse to answer (say "I don't know") if the answer isn't supported by retrieved context<br>
6. Source display — show which document(s)/chunk(s) were used to generate each answer<br>
7. Web interface — wrap the assistant in a simple interactive UI (here Streamlit )<br>
---

## Installation & Setup
1. Clone the repo [https://github.com/lubero07/ML-NLP-LearnerSpace.git](https://github.com/lubero07/ML-NLP-LearnerSpace.git)
2. Move to Project directory
   ```text
   cd ML-NLP-LearnerSpace/"RAG - final project"
4. Configure Environment and Dependencies
   ```text
   # Initialise and activate virtual environment
   python -m venv venv
   ```
   (For Windows)
   ```text
   .\venv\Scripts\activate
   ```
   (For Mac/Linux)
   ```text
   source venv/bin/activate #(for linux/mac)
   ```
5. Install all frozen dependencies
   ```text
   pip install -r requirements.txt
   ```
6. Set the API Credentials<br>
   (For Windows)
   ```text
   $env:GEMINI_API_KEY="your_actual_api_key_here"
   ```
   (For Mac/Linux)
   ```text
   export GEMINI_API_KEY="your_actual_api_key_here"
   
7. Launch the application
   ```text
   streamlit run app.py
   ```
    ##### Initial setup would take time for downloading the embedding model ..
---

## 📁 Repository Structure

```text
ML-NLP-LearnerSpace/
└── iitb-rag-app/
    ├── data/                    # Store your academic PDFs here
    │   ├── Academic_Calendar_2026-27_FINAL.pdf
    │   └── ugrulebook.pdf
    ├── app.py                   # Streamlit Frontend UI
    ├── main.py                  # Core RAG Backend Logic
    ├── requirements.txt         # Frozen dependencies
    └── .gitignore               # Excludes environment keys & virtual environment
