import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from typing import List, Optional
import uvicorn
from config import Config
from src.document_processor import DocumentProcessor
from src.rag_pipeline import RAGPipeline

# Initialize FastAPI app
app = FastAPI(
    title="RAG Document Assistant",
    description="A Retrieval-Augmented Generation system for answering questions based on uploaded documents",
    version="1.0.0"
)

# Setup templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize components
doc_processor = DocumentProcessor()
rag_pipeline = RAGPipeline()

# Ensure upload directory exists
os.makedirs("uploads", exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with upload and query interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document"""
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        file_extension = os.path.splitext(file.filename)[1].lower()
        if file_extension not in Config.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed types: {', '.join(Config.ALLOWED_EXTENSIONS)}"
            )
        
        # Save file
        file_path = os.path.join("uploads", file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Validate file size
        if not doc_processor.validate_file(file_path):
            os.remove(file_path)
            raise HTTPException(
                status_code=400, 
                detail=f"File too large. Maximum size: {Config.MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        # Process document
        document_data = doc_processor.process_document(file_path)
        
        # Add to vector database
        document_id = rag_pipeline.vector_db.add_document(document_data)
        
        return {
            "success": True,
            "document_id": document_id,
            "filename": file.filename,
            "chunks_processed": len(document_data['chunks']),
            "message": "Document uploaded and processed successfully"
        }
        
    except Exception as e:
        # Clean up file if it exists
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
        
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(question: str = Form(...)):
    """Query the uploaded documents"""
    try:
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # Get answer from RAG pipeline
        result = rag_pipeline.answer_question(question)
        
        return {
            "success": True,
            "question": question,
            "answer": result['answer'],
            "sources": result['sources'],
            "context_used": result['context_used'],
            "num_documents_retrieved": result['num_documents_retrieved']
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    """List all uploaded documents"""
    try:
        documents = rag_pipeline.vector_db.list_documents()
        return {
            "success": True,
            "documents": documents,
            "total_count": len(documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a specific document"""
    try:
        success = rag_pipeline.vector_db.delete_document(document_id)
        if success:
            return {"success": True, "message": "Document deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/{document_id}/summary")
async def get_document_summary(document_id: str):
    """Get a summary of a specific document"""
    try:
        summary = rag_pipeline.get_document_summary(document_id)
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    """Get database statistics"""
    try:
        stats = rag_pipeline.vector_db.get_stats()
        config_status = rag_pipeline.is_configured()
        return {
            "success": True,
            "database_stats": stats,
            "configuration": config_status
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear")
async def clear_database():
    """Clear all documents from the database"""
    try:
        success = rag_pipeline.vector_db.clear_database()
        # Also clear uploaded files
        if os.path.exists("uploads"):
            shutil.rmtree("uploads")
            os.makedirs("uploads", exist_ok=True)
        
        return {
            "success": True,
            "message": "Database and uploaded files cleared successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "RAG Document Assistant",
        "version": "1.0.0"
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.DEBUG
    )
