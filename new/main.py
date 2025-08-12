import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import uvicorn
from config import get_llm, get_embeddings
from document_processor import process_pdf_files
from vectorstore import create_vectorstore
from chains import create_conversational_rag_chain
from search import web_search

app = FastAPI(title="DocuX API", description="Chat with PDFs using FastAPI and Groq")

# Pydantic models for request/response
class QueryRequest(BaseModel):
    session_id: str = "default_session"
    question: str

class QueryResponse(BaseModel):
    answer: str
    chat_history: List[dict]

# In-memory session store
session_store = {}

# Dependency to get vectorstore and rag_chain
async def get_rag_chain():
    return session_store.get("rag_chain")

@app.post("/upload_pdf", response_model=dict)
async def upload_pdf(files: List[UploadFile] = File(...)):
    try:
        documents = await process_pdf_files(files)
        embeddings = get_embeddings()
        vectorstore = create_vectorstore(documents, embeddings)
        retriever = vectorstore.as_retriever()
        llm = get_llm()
        rag_chain = create_conversational_rag_chain(llm, retriever, session_store)
        session_store["rag_chain"] = rag_chain
        return {"message": "PDFs processed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDFs: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, rag_chain=Depends(get_rag_chain)):
    if not rag_chain:
        raise HTTPException(status_code=400, detail="No PDFs processed. Please upload PDFs first.")
    
    try:
        response = rag_chain.invoke(
            {"input": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        answer = response["answer"]
        
        # Fallback to web search if answer is insufficient
        if "I don't know" in answer or not answer.strip():
            web_answer = await web_search(request.question)
            answer = web_answer if web_answer else "No relevant information found."
        
        session_history = session_store.get(request.session_id, [])
        return QueryResponse(answer=answer, chat_history=session_history.messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)