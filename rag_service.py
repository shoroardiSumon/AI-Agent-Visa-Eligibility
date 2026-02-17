# RAG logic: chunk, embed, store, retrieve, LLM answer generation

import os
from typing import List, Tuple
import faiss
import numpy as np
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from docx import Document
from dotenv import load_dotenv
import json

# OCR imports
try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("Warning: OCR not available. Install pillow and pytesseract for image support.")

# Load environment variables from .env file
load_dotenv()

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ------------------------
# TEXT EXTRACTION
# ------------------------
def extract_text(file_path: str) -> str:
    """Extract text from various file formats with OCR support for images."""
    ext = file_path.split(".")[-1].lower()
    text = ""
    
    try:
        if ext == "pdf":
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif ext in ["doc", "docx"]:
            doc = Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif ext == "txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext in ["jpeg", "jpg", "png", "bmp", "tiff"]:
            # Use OCR for images
            if OCR_AVAILABLE:
                image = Image.open(file_path)
                text = pytesseract.image_to_string(image)
            else:
                print(f"Warning: Skipping image file {file_path} - OCR not available")
                text = f"[Image file: {os.path.basename(file_path)} - OCR not installed]"
        else:
            print(f"Warning: Unsupported file format: {ext}")
            text = f"[Unsupported file format: {ext}]"
    except Exception as e:
        print(f"Error extracting text from {file_path}: {e}")
        text = f"[Error reading file: {os.path.basename(file_path)}]"
    
    return text

# ------------------------
# CHUNKING
# ------------------------
def chunk_text(text: str, chunk_size=500, overlap=50) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n", " ", "."]
    )
    return splitter.split_text(text)

# ------------------------
# EMBEDDING (with batching)
# ------------------------
def embed_texts(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """Embed texts in batches for better performance."""
    if not texts:
        return []
    
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            res = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch
            )
            # Extract embeddings in order
            batch_embeddings = [item.embedding for item in res.data]
            embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"Error embedding batch {i//batch_size}: {e}")
            # Fallback: embed one by one
            for t in batch:
                try:
                    res = client.embeddings.create(
                        model="text-embedding-3-small",
                        input=t
                    )
                    embeddings.append(res.data[0].embedding)
                except Exception as e2:
                    print(f"Error embedding single text: {e2}")
                    # Use zero vector as fallback
                    embeddings.append([0.0] * 1536)  # text-embedding-3-small dimension
    
    return embeddings

# ------------------------
# FAISS INDEX
# ------------------------
def create_faiss_index(embeddings: List[List[float]]):
    """Create FAISS index from embeddings."""
    if not embeddings:
        return None
    
    embeddings_array = np.array(embeddings).astype("float32")
    dim = embeddings_array.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings_array)
    return index

# ------------------------
# RETRIEVE RELEVANT CHUNKS (with safety)
# ------------------------
def retrieve(query: str, index, chunks: List[str], top_k=5) -> List[str]:
    """Retrieve top-k relevant chunks with safety checks."""
    if not chunks or index is None:
        print("Warning: Empty chunks or invalid index")
        return []
    
    if index.ntotal == 0:
        print("Warning: FAISS index is empty")
        return []
    
    try:
        q_embed = client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding
        
        # Limit top_k to available chunks
        actual_k = min(top_k, len(chunks), index.ntotal)
        
        D, I = index.search(np.array([q_embed], dtype="float32"), actual_k)
        
        # Filter out invalid indices (-1 means not found)
        results = []
        for idx in I[0]:
            if idx >= 0 and idx < len(chunks):
                results.append(chunks[idx])
        
        return results
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []

# ------------------------
# GENERATE LLM ANSWER (with validation)
# ------------------------
def generate_answer(user_info: dict, relevant_chunks: List[str]) -> dict:
    """Generate visa assessment with validation and fallback."""
    # Format relevant chunks for better readability
    if not relevant_chunks:
        formatted_chunks = "[No relevant documents found]"
    else:
        formatted_chunks = "\n\n".join(
            f"[Document {i+1}]:\n{chunk}" 
            for i, chunk in enumerate(relevant_chunks)
        )
    
    prompt = f"""You are a Canadian visa assessment AI specializing in tourist visa applications.

Your task is to evaluate the applicant based on the information provided below.

=== APPLICANT INFORMATION ===
{user_info}

=== OFFICIAL CANADIAN VISA REQUIREMENTS (Top {len(relevant_chunks)} Relevant Sections) ===
{formatted_chunks}

=== ASSESSMENT CRITERIA ===
Based on the information above, assess:

1. ELIGIBILITY: Does the applicant meet the requirements?
2. RISK LEVEL: Assess risk (ties to home country, financial stability, travel history)
3. VISA SCORE: Calculate 0-100 based on requirements
4. REASON: Provide detailed explanation for your decision
5. MISSING INFO: What documents or information are missing?
6. RECOMMENDATIONS: How can the applicant improve their application?

=== GUIDELINES ===
- Base decision on provided information
- If information is missing, list it under MISSING INFO
- Be thorough but fair in your assessment
- Provide actionable recommendations

You MUST respond with ONLY valid JSON (no markdown, no extra text):
{{
  "eligibility": "Eligible" or "Not Eligible" or "Pending Review",
  "risk_level": "Low" or "Medium" or "High",
  "visa_score": <integer 0-100>,
  "reason": "<detailed explanation>",
  "missing_info": ["<list of missing items>"],
  "recommendations": ["<list of recommendations>"]
}}
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.3
        )
        
        result_text = response.choices[0].message.content
        result = json.loads(result_text)
        
        # Validate required fields
        required_fields = ["eligibility", "risk_level", "visa_score", "reason", "missing_info", "recommendations"]
        for field in required_fields:
            if field not in result:
                result[field] = get_default_value(field)
        
        # Validate data types and ranges
        result["visa_score"] = max(0, min(100, int(result.get("visa_score", 0))))
        if not isinstance(result.get("missing_info"), list):
            result["missing_info"] = []
        if not isinstance(result.get("recommendations"), list):
            result["recommendations"] = []
        
        return result
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON response: {e}")
        return get_fallback_response(user_info, "JSON parsing error")
    except Exception as e:
        print(f"Error generating answer: {e}")
        return get_fallback_response(user_info, str(e))

def get_default_value(field: str):
    """Get default value for missing fields."""
    defaults = {
        "eligibility": "Pending Review",
        "risk_level": "Medium",
        "visa_score": 50,
        "reason": "Unable to complete full assessment",
        "missing_info": ["Complete application review needed"],
        "recommendations": ["Please provide all required documents"]
    }
    return defaults.get(field, "")

def get_fallback_response(user_info: dict, error_msg: str) -> dict:
    """Return a safe fallback response when LLM fails."""
    return {
        "eligibility": "Pending Review",
        "risk_level": "Medium",
        "visa_score": 50,
        "reason": f"Assessment could not be completed automatically. Error: {error_msg}. Please review manually.",
        "missing_info": [
            "Manual review required",
            "All supporting documents",
            "Complete application verification"
        ],
        "recommendations": [
            "Please submit your application for manual review",
            "Ensure all required documents are included",
            "Contact visa office for assistance"
        ]
    }

# ------------------------
# INDEX PERSISTENCE
# ------------------------
def save_index_and_chunks(index, chunks: List[str], index_path: str = "faiss_index.bin", chunks_path: str = "chunks.json"):
    """Save FAISS index and chunks to disk for persistence."""
    try:
        if index is not None:
            faiss.write_index(index, index_path)
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"Successfully saved index and {len(chunks)} chunks")
    except Exception as e:
        print(f"Error saving index: {e}")

def load_index_and_chunks(index_path: str = "faiss_index.bin", chunks_path: str = "chunks.json") -> Tuple[any, List[str]]:
    """Load FAISS index and chunks from disk."""
    try:
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            index = faiss.read_index(index_path)
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            print(f"Successfully loaded index with {len(chunks)} chunks")
            return index, chunks
        else:
            print("No saved index found")
            return None, []
    except Exception as e:
        print(f"Error loading index: {e}")
        return None, []
