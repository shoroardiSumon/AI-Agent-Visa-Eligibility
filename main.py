# FastAPI endpoints for visa application analysis using RAG approach

import os
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from pydantic import BaseModel, Field
from rag_service import extract_text, chunk_text, embed_texts, create_faiss_index, retrieve, generate_answer, save_index_and_chunks, load_index_and_chunks

app = FastAPI(
    title="Visa Application Analyzer",
    description="AI-powered visa application analysis using RAG approach",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response Models
class VisaAnalysisResult(BaseModel):
    eligibility: str = Field(..., description="Eligibility status: Eligible/Not Eligible")
    risk_level: str = Field(..., description="Risk assessment: Low/Medium/High")
    visa_score: int = Field(..., ge=0, le=100, description="Visa approval score (0-100)")
    reason: str = Field(..., description="Detailed reason for the assessment")
    missing_info: List[str] = Field(default=[], description="List of missing information or documents")
    recommendations: Optional[List[str]] = Field(default=[], description="Recommendations to improve application")

class VisaAnalysisResponse(BaseModel):
    success: bool = Field(..., description="Whether the analysis was successful")
    message: str = Field(..., description="Response message")
    data: Optional[VisaAnalysisResult] = Field(None, description="Analysis result data")
    timestamp: str = Field(..., description="Timestamp of the analysis")

# Root endpoint
@app.get("/")
async def root():
    return {"message": "Welcome to Visa Application Analyzer", "docs": "http://127.0.0.1:8000/docs"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Preload knowledge base for long-term memory
knowledge_chunks = []
knowledge_embeddings = []
knowledge_index = None

# Try to load from saved index first
KNOWLEDGE_INDEX_PATH = "knowledge_faiss_index.bin"
KNOWLEDGE_CHUNKS_PATH = "knowledge_chunks.json"

print("Loading knowledge base...")
knowledge_index, knowledge_chunks = load_index_and_chunks(KNOWLEDGE_INDEX_PATH, KNOWLEDGE_CHUNKS_PATH)

# If no saved index, build from knowledge_base folder
if not knowledge_chunks or knowledge_index is None:
    print("Building knowledge base from files...")
    try:
        if not os.path.exists("knowledge_base"):
            print("Warning: knowledge_base folder not found")
        else:
            for fname in os.listdir("knowledge_base"):
                path = os.path.join("knowledge_base", fname)
                try:
                    text = extract_text(path)
                    if text.strip():  # Only add non-empty text
                        knowledge_chunks += chunk_text(text)
                except Exception as e:
                    print(f"Warning: Could not process {fname}: {e}")
            
            if knowledge_chunks:
                print(f"Embedding {len(knowledge_chunks)} knowledge chunks...")
                knowledge_embeddings = embed_texts(knowledge_chunks)
                knowledge_index = create_faiss_index(knowledge_embeddings)
                
                # Save for future use
                save_index_and_chunks(knowledge_index, knowledge_chunks, KNOWLEDGE_INDEX_PATH, KNOWLEDGE_CHUNKS_PATH)
                print(f"Successfully loaded {len(knowledge_chunks)} knowledge chunks")
            else:
                print("Warning: No knowledge base content found")
    except Exception as e:
        print(f"Warning: Could not load knowledge base: {e}")
        # Initialize empty knowledge base
        knowledge_chunks = []
        knowledge_embeddings = []
        knowledge_index = None
else:
    print(f"Loaded {len(knowledge_chunks)} chunks from saved index")

@app.post("/analyze-visa", tags=["Analysis"], summary="Analyze Visa Application", response_model=VisaAnalysisResponse)
async def analyze_visa(
    full_name: str = Form(..., description="Full name of the applicant"),
    age: int = Form(..., description="Age of the applicant"),
    nationality: str = Form(..., description="Nationality of the applicant"),
    travel_history: str = Form(..., description="Travel history details"),
    bank_balance: float = Form(..., description="Current bank balance"),
    purpose_of_travel: str = Form(..., description="Purpose of travel"),
    files: List[UploadFile] = File(..., description="Supporting documents (PDF, DOCX, TXT)")
):
    user_info = {
        "full_name": full_name,
        "age": age,
        "nationality": nationality,
        "travel_history": travel_history,
        "bank_balance": bank_balance,
        "purpose_of_travel": purpose_of_travel
    }

    # Step 1: Extract text from uploaded files
    all_text = ""
    file_paths = []
    for f in files:
        file_path = os.path.join(UPLOAD_FOLDER, f.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await f.read())
        all_text += extract_text(file_path) + "\n"
        file_paths.append(file_path)

    # Step 2: Chunk user documents
    user_chunks = chunk_text(all_text)
    if not user_chunks:
        from datetime import datetime
        return VisaAnalysisResponse(
            success=False,
            message="No text content could be extracted from uploaded files",
            data=None,
            timestamp=datetime.utcnow().isoformat() + "Z"
        )
    
    user_embeddings = embed_texts(user_chunks)
    user_index = create_faiss_index(user_embeddings)

    # Step 3: Combine long-term knowledge + user documents
    combined_chunks = knowledge_chunks + user_chunks
    if knowledge_index is not None and user_index is not None:
        # Combine both indexes by creating new combined index
        combined_embeddings = []
        # We don't store knowledge_embeddings, so we'll use separate retrieval
        # For now, just use user_index if no knowledge or vice versa
        if len(knowledge_chunks) > 0:
            combined_index = create_faiss_index(embed_texts(combined_chunks))
        else:
            combined_index = user_index
            combined_chunks = user_chunks
    else:
        combined_index = user_index if user_index else knowledge_index
        if not combined_index:
            from datetime import datetime
            return VisaAnalysisResponse(
                success=False,
                message="Could not create search index",
                data=None,
                timestamp=datetime.utcnow().isoformat() + "Z"
            )

    # Step 4: Retrieve relevant chunks
    query_text = f"{user_info}"
    relevant_chunks = retrieve(query_text, combined_index, combined_chunks, top_k=5)

    # Step 5: Generate LLM answer
    result = generate_answer(user_info, relevant_chunks)

    # Step 6: Delete uploaded files
    for path in file_paths:
        os.remove(path)

    # Return structured response
    from datetime import datetime
    return VisaAnalysisResponse(
        success=True,
        message="Visa application analysis completed successfully",
        data=result,
        timestamp=datetime.utcnow().isoformat() + "Z"
    )
