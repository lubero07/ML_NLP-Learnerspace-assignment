import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from google import genai

def load_docs(data_folder="data"):
    if not os.path.exists(data_folder):
        print(f"❌ Error: Data folder '{data_folder}' not found.")
        return []
    all_docs = []
    for file in os.listdir(data_folder):
        if file.endswith(".pdf"):
            file_path = os.path.join(data_folder, file)
            print(f"Reading: {file}...")
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            if text.strip():        
                all_docs.append({"source": file, "text": text})
    return all_docs

def chunk_docs(docs,chunk_size=500,chunk_overlap=50):
    all_chunks = []
    for file in docs:
        text = file["text"]
        source = file["source"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            all_chunks.append({"source": source, "text": chunk_text})
            start += (chunk_size - chunk_overlap)
    return all_chunks

def create_vector_db(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts,normalize_embeddings=True,show_progress_bar=True)
    embeddings_array = np.array(embeddings).astype("float32")
    dimension = embeddings_array.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_array)
    return index , model

def ask_assistant(query, index, model, chunks, k=3):
    query_vector = model.encode([query],normalize_embeddings=True).astype("float32")
    distances, indices = index.search(query_vector, k)
    retrieved_context = ""
    sources_used = set()
    for idx in indices[0]:
        if idx!=-1 and idx < len(chunks):
            match = chunks[idx]
            retrieved_context += f"\n--- Source: {match['source']} ---\n{match['text']}\n"
            sources_used.add(match['source'])
    system_instruction = ("You are IITB Insti-Assist, a helpful RAG AI assistant. "
        "Answer the user's question using ONLY the provided context below. "
        "If the answer is not fully supported by the context, reply exactly with: 'I don't know.' "
        " Do not make up information or use external knowledge.")
    
    user_prompt = f"Context:\n{retrieved_context}\n\nQuestion: {query}"
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model = 'gemini-3.5-flash',
        contents=f"{system_instruction}\n\n{user_prompt}" 
        )

    return response.text, list(sources_used)

if __name__ == "__main__":
    docs = load_docs()
    print(f"Loaded {len(docs)} documents.")
    chunks = chunk_docs(docs)
    print(f"created {len(chunks)} text chunks for database !!")
    print("embedding chunks and building FAISS index ...")
    index,model = create_vector_db(chunks)
    print("FAISS index built successfully.\n")
    while True:
        user_query=input("Ask a question about IITB(or type 'exit'): ")
        if user_query.lower() == 'exit':
            break
        answer, sources = ask_assistant(user_query,index,model,chunks)
        print(f"\n Answer: {answer}")
        print(f"Sources used: {sources}\n"+"-"*40+"\n")
    """
from google import genai
import os

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

test_models = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-2.0-flash",
]

for m in test_models:
    try:
        response = client.models.generate_content(
            model=m,
            contents="Say hello."
        )
        print(f"✅ {m} works")
    except Exception as e:
        print(f"❌ {m} -> {e}")"""