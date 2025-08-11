
# services/vector_store_service.py
import chromadb
from langchain.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.schema import Document
from typing import List, Dict, Any
import os

class VectorStoreService:
    def __init__(self):
        self.embeddings = SentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Initialize ChromaDB
        self.persist_directory = "./chroma_db"
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.vector_store = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name="documents"
        )
    
    def add_documents(self, texts: List[str], source: str):
        """Add document chunks to vector store"""
        documents = []
        for i, text in enumerate(texts):
            doc = Document(
                page_content=text,
                metadata={
                    "source": source,
                    "chunk_id": i
                }
            )
            documents.append(doc)
        
        self.vector_store.add_documents(documents)
        self.vector_store.persist()
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Search for similar documents"""
        return self.vector_store.similarity_search(query, k=k)
    
    def get_document_list(self) -> Dict[str, Any]:
        """Get list of all documents in the vector store"""
        try:
            collection = self.vector_store._collection
            all_docs = collection.get()
            
            sources = set()
            if 'metadatas' in all_docs and all_docs['metadatas']:
                for metadata in all_docs['metadatas']:
                    if metadata and 'source' in metadata:
                        sources.add(metadata['source'])
            
            return {
                "total_documents": len(sources),
                "document_sources": list(sources),
                "total_chunks": len(all_docs.get('ids', []))
            }
        except Exception as e:
            return {"error": str(e)}
    
    def delete_document(self, source: str):
        """Delete all chunks of a specific document"""
        try:
            collection = self.vector_store._collection
            all_docs = collection.get()
            
            ids_to_delete = []
            if 'metadatas' in all_docs and all_docs['metadatas']:
                for i, metadata in enumerate(all_docs['metadatas']):
                    if metadata and metadata.get('source') == source:
                        ids_to_delete.append(all_docs['ids'][i])
            
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
                self.vector_store.persist()
        except Exception as e:
            raise Exception(f"Error deleting document: {str(e)}")