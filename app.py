import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import openai

# Constants
UPLOAD_DIR = "./uploads"
CHUNK_SIZE = 200
OVERLAP = 50
MAX_FILE_SIZE_MB = 10
openai.api_key = os.getenv("Add api key here")

app = FastAPI()

# In-memory storage for chunks
documents = {}

class Document(BaseModel):
    docId: str
    filename: str
    size: int

class ChatRequest(BaseModel):
    docId: str
    message: str

class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, str]]

# Helper: Chunk text
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# Helper: Retrieve top-k chunks
def retrieve_top_chunks(chunks, query, k=3):
    vectorizer = TfidfVectorizer()
    chunk_vectors = vectorizer.fit_transform(chunks)
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, chunk_vectors).flatten()
    top_indices = similarities.argsort()[-k:][::-1]
    return [(chunks[i], similarities[i]) for i in top_indices]

# Endpoint: Upload file
@app.post("/upload", response_model=Document)
async def upload_file(file: UploadFile = File(...)):
    if file.content_type not in ["text/plain", "text/markdown"]:
        raise HTTPException(status_code=400, detail="Unsupported file type. Only .txt and .md are allowed.")
    
    file_size = len(await file.read())
    if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds the limit of 10 MB.")
    
    file_location = os.path.join(UPLOAD_DIR, file.filename)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with open(file_location, "wb") as f:
        f.write(await file.read())
    
    with open(file_location, "r") as f:
        text = f.read()
    
    chunks = chunk_text(text)
    docId = os.path.splitext(file.filename)[0]
    documents[docId] = chunks
    
    return Document(docId=docId, filename=file.filename, size=file_size)

# Endpoint: Chat
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    docId = request.docId
    message = request.message
    
    if docId not in documents:
        raise HTTPException(status_code=404, detail="Document not found.")
    
    chunks = documents[docId]
    top_chunks = retrieve_top_chunks(chunks, message)
    context = "\n".join([chunk for chunk, _ in top_chunks])
    
    try:
        response = openai.Completion.create(
            engine="text-davinci-003",
            prompt=f"Answer only using the provided context snippets. If the answer isn’t supported by the context, reply: ‘I couldn’t find that in the document.’ Be concise.\n\nContext:\n{context}\n\nQuestion: {message}\nAnswer:",
            max_tokens=150
        )
        answer = response.choices[0].text.strip()
        citations = [{"chunkId": f"c{i+1}", "preview": chunk[:50]} for i, (chunk, _) in enumerate(top_chunks)]
        return ChatResponse(answer=answer, citations=citations)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calling OpenAI API: {str(e)}")