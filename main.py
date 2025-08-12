# main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import os
from dotenv import load_dotenv

from services.document_service import DocumentService
from services.llm_service import LLMService
from services.web_search_service import WebSearchService
from services.vector_store_service import VectorStoreService
import warnings
warnings.filterwarnings("ignore")

load_dotenv()

app = FastAPI(title="Document Processing LLM Application", version="1.0.0")

# Initialize services
document_service = DocumentService()
vector_store_service = VectorStoreService()
llm_service = LLMService()
web_search_service = WebSearchService()

class QueryRequest(BaseModel):
    question: str
    use_context: bool = True

class QueryResponse(BaseModel):
    answer: str
    source: str  # "document" or "web_search"
    sources: Optional[List[str]] = None

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Welcome to the Document Processing LLM Application"}

@app.post("/upload-documents/")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload and process multiple documents"""
    try:
        results = []
        for file in files:
            # Save uploaded file temporarily
            temp_path = f"temp_{file.filename}"
            with open(temp_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            # Extract text from document
            text = document_service.extract_text(temp_path, file.filename)
            
            # Process and store in vector database
            chunks = document_service.chunk_text(text)
            vector_store_service.add_documents(chunks, file.filename)
            
            # Clean up temporary file
            os.remove(temp_path)
            
            results.append({
                "filename": file.filename,
                "chunks_created": len(chunks),
                "status": "processed"
            })
        
        return JSONResponse(content={"results": results})
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the system with context from documents or web search"""
    try:
        if request.use_context:
            # First try to find relevant documents
            relevant_docs = vector_store_service.similarity_search(request.question)
            
            if relevant_docs:
                # Generate response using document context
                context = "\n".join([doc.page_content for doc in relevant_docs])
                answer = llm_service.generate_response_with_context(
                    request.question, context
                )
                
                sources = list(set([doc.metadata.get('source', 'Unknown') 
                                 for doc in relevant_docs]))
                
                return QueryResponse(
                    answer=answer,
                    source="document",
                    sources=sources
                )
        
        # If no relevant documents found or use_context is False, use web search
        search_results = web_search_service.search(request.question)
        web_context = web_search_service.extract_context_from_results(search_results)
        
        if web_context:
            answer = llm_service.generate_response_with_context(
                request.question, web_context
            )
            return QueryResponse(
                answer=answer,
                source="web_search",
                sources=[result.get('url', '') for result in search_results[:3]]
            )
        else:
            # Fallback to general LLM response
            answer = llm_service.generate_general_response(request.question)
            return QueryResponse(
                answer=answer,
                source="llm_knowledge",
                sources=None
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/")
async def list_documents():
    """List all processed documents"""
    return vector_store_service.get_document_list()

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a specific document from the vector store"""
    try:
        vector_store_service.delete_document(filename)
        return {"message": f"Document {filename} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
