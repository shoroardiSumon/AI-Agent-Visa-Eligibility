# Visa Application Analyzer - RAG Service

AI-powered visa application analysis using Retrieval-Augmented Generation (RAG) approach.

## Features

✅ **Intelligent Document Processing**
- Extract text from PDF, DOCX, TXT, and image files (with OCR)
- Smart text chunking with overlap for context preservation
- Batch embedding for high performance

✅ **Advanced RAG Implementation**
- FAISS vector search for semantic retrieval
- Index persistence to avoid re-embedding on restart
- Safe retrieval with validation and fallback handling
- Top-5 most relevant chunk selection

✅ **Robust AI Assessment**
- GPT-4 powered visa eligibility analysis
- Risk assessment and scoring (0-100)
- Structured JSON output with validation
- Graceful fallback for error cases

## Recent Improvements (Production-Ready RAG)

### 1. **Enhanced Text Extraction**
- Added OCR support for images (JPEG, PNG, BMP, TIFF) using Tesseract
- Proper error handling for unsupported formats
- Safe encoding handling for text files

### 2. **Performance Optimization**
- **Batch Embedding**: Process up to 100 texts per API call (was: 1 per call)
- **Index Persistence**: Save/load FAISS index to avoid re-embedding
- Reduced startup time from minutes to seconds

### 3. **Reliability & Safety**
- **Retrieval Safety**: Handle invalid FAISS indices, empty results, and edge cases
- **Output Validation**: Validate LLM JSON responses with fallback handling
- **Error Recovery**: Graceful degradation when services fail

### 4. **Security**
- `.env` file excluded from git (use `.env.example` as template)
- API keys never committed to repository
- Uploaded files automatically cleaned up

## Installation

### Prerequisites
- Python 3.8+
- Tesseract OCR (for image processing)

#### Install Tesseract
**Windows:**
```powershell
# Download and install from: https://github.com/UB-Mannheim/tesseract/wiki
# Add installation path to system PATH (usually C:\Program Files\Tesseract-OCR)
```

**Mac:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

### Setup

1. **Clone the repository**
```bash
cd d:\AI-Project\TestVisaAgent
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
# Copy .env.example to .env
copy .env.example .env  # Windows
# cp .env.example .env  # Mac/Linux

# Edit .env and add your OpenAI API key
notepad .env  # Windows
# nano .env  # Mac/Linux
```

5. **Add knowledge base documents**
```bash
# Place your visa requirement documents in the knowledge_base folder
# Supported formats: PDF, DOCX, TXT, images (with OCR)
```

## Usage

### Start the API Server
```bash
uvicorn main:app --reload --port 8000
```

The API will be available at: `http://127.0.0.1:8000`
API Documentation: `http://127.0.0.1:8000/docs`

### Test the API
```bash
# Open the interactive API docs
# Navigate to http://127.0.0.1:8000/docs
# Try the /analyze-visa endpoint with test data
```

## API Endpoints

### `POST /analyze-visa`
Analyze a visa application with supporting documents.

**Request:**
- `full_name`: Applicant's full name
- `age`: Age
- `nationality`: Nationality
- `travel_history`: Travel history details
- `bank_balance`: Current bank balance
- `purpose_of_travel`: Purpose of travel
- `files`: List of supporting documents

**Response:**
```json
{
  "success": true,
  "message": "Visa application analysis completed successfully",
  "data": {
    "eligibility": "Eligible",
    "risk_level": "Low",
    "visa_score": 85,
    "reason": "Detailed assessment...",
    "missing_info": ["List of missing items"],
    "recommendations": ["List of recommendations"]
  },
  "timestamp": "2026-02-16T12:00:00Z"
}
```

## How RAG Works in This Project

### Top-5 Chunk Selection Process

1. **Document Processing**
   - Documents are split into chunks (500 chars, 50 overlap)
   - Uses recursive splitting with smart separators

2. **Embedding**
   - Each chunk converted to vector using `text-embedding-3-small`
   - Batched API calls (100 chunks/request) for speed

3. **Indexing**
   - Vectors stored in FAISS index (L2 distance)
   - Index persisted to disk for fast restart

4. **Retrieval**
   - Query embedded using same model
   - FAISS returns top-5 nearest chunks by L2 distance
   - Invalid indices filtered out

5. **Generation**
   - Top-5 chunks sent to GPT-4 with applicant info
   - Structured assessment generated
   - Output validated and fallback applied if needed

## Architecture

```
User Upload → Extract Text → Chunk → Embed → FAISS Index
                                                   ↓
                                              Retrieve Top-5
                                                   ↓
                                         GPT-4 Assessment
                                                   ↓
                                         Structured Response
```

## Project Structure

```
TestVisaAgent/
├── main.py                    # FastAPI endpoints
├── rag_service.py            # RAG logic (extract, chunk, embed, retrieve, generate)
├── requirements.txt          # Python dependencies
├── .env.example             # Environment template
├── .gitignore              # Git ignore rules
├── knowledge_base/         # Long-term knowledge documents
├── uploads/               # Temporary upload folder
└── __pycache__/          # Python cache
```

## Configuration

### Chunk Settings
Edit `rag_service.py`:
```python
chunk_size=500      # Characters per chunk
overlap=50          # Overlap between chunks
```

### Retrieval Settings
Edit `main.py`:
```python
top_k=5  # Number of chunks to retrieve
```

### Embedding Batch Size
Edit `rag_service.py`:
```python
batch_size=100  # Embeddings per API call
```

## Troubleshooting

### OCR Not Working
```bash
# Verify Tesseract installation
tesseract --version

# Check PATH includes Tesseract
echo %PATH%  # Windows
# echo $PATH  # Mac/Linux
```

### Slow Embedding
- Reduce chunk size or knowledge base size
- Check internet connection
- Verify OpenAI API rate limits

### Index Not Loading
- Delete `*.bin` and `*_chunks.json` files to rebuild
- Check file permissions
- Verify FAISS installation

## Security Notes

⚠️ **IMPORTANT:**
- Never commit `.env` file with API keys
- Rotate API keys if accidentally exposed
- Review `.gitignore` before committing

## Future Improvements

- [ ] Switch to cosine similarity (normalize embeddings)
- [ ] Add reranking for better relevance
- [ ] Support more file formats
- [ ] Add caching for repeated queries
- [ ] Monitoring and logging
- [ ] Rate limiting and authentication

## License

MIT

## Support

For issues or questions, please review the code comments or check the API documentation at `/docs`.
