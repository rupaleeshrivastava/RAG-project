import os
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from config import Config

class VectorDatabase:
    def __init__(self):
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=Config.CHROMA_PERSIST_DIRECTORY)
        
        # Use sentence transformer embedding function
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=Config.EMBEDDING_MODEL
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_document(self, document_data: Dict[str, Any]) -> str:
        """Add a document to the vector database"""
        try:
            # Prepare data for ChromaDB
            ids = []
            documents = []
            metadatas = []
            
            for chunk in document_data['chunks']:
                ids.append(chunk['chunk_id'])
                documents.append(chunk['text'])
                
                # Create metadata for each chunk
                metadata = {
                    'document_id': chunk['document_id'],
                    'chunk_index': chunk['chunk_index'],
                    'file_name': document_data['file_name'],
                    'file_type': document_data['metadata']['file_type'],
                    'chunk_size': chunk['metadata']['chunk_size'],
                    'token_count': chunk['metadata']['token_count']
                }
                metadatas.append(metadata)
            
            # Add to collection
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            
            return document_data['document_id']
            
        except Exception as e:
            raise Exception(f"Error adding document to vector database: {str(e)}")
    
    def search_documents(self, query: str, n_results: int = None) -> List[Dict[str, Any]]:
        """Search for similar documents based on query"""
        if n_results is None:
            n_results = Config.MAX_RETRIEVED_DOCS
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results
            search_results = []
            for i in range(len(results['ids'][0])):
                result = {
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                }
                search_results.append(result)
            
            return search_results
            
        except Exception as e:
            raise Exception(f"Error searching documents: {str(e)}")
    
    def get_document_by_id(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document"""
        try:
            results = self.collection.get(
                where={'document_id': document_id},
                include=['documents', 'metadatas']
            )
            
            document_chunks = []
            for i in range(len(results['ids'])):
                chunk = {
                    'id': results['ids'][i],
                    'text': results['documents'][i],
                    'metadata': results['metadatas'][i]
                }
                document_chunks.append(chunk)
            
            # Sort by chunk index
            document_chunks.sort(key=lambda x: x['metadata']['chunk_index'])
            
            return document_chunks
            
        except Exception as e:
            raise Exception(f"Error retrieving document: {str(e)}")
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document from the vector database"""
        try:
            # Get all chunk IDs for the document
            results = self.collection.get(
                where={'document_id': document_id},
                include=['metadatas']
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                return True
            
            return False
            
        except Exception as e:
            raise Exception(f"Error deleting document: {str(e)}")
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the database"""
        try:
            # Get all unique documents
            results = self.collection.get(include=['metadatas'])
            
            documents = {}
            for metadata in results['metadatas']:
                doc_id = metadata['document_id']
                if doc_id not in documents:
                    documents[doc_id] = {
                        'document_id': doc_id,
                        'file_name': metadata['file_name'],
                        'file_type': metadata['file_type'],
                        'chunk_count': 0
                    }
                documents[doc_id]['chunk_count'] += 1
            
            return list(documents.values())
            
        except Exception as e:
            raise Exception(f"Error listing documents: {str(e)}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            collection_stats = self.collection.count()
            documents = self.list_documents()
            
            stats = {
                'total_chunks': collection_stats,
                'total_documents': len(documents),
                'collection_name': 'documents',
                'embedding_model': Config.EMBEDDING_MODEL
            }
            
            return stats
            
        except Exception as e:
            raise Exception(f"Error getting database stats: {str(e)}")
    
    def clear_database(self) -> bool:
        """Clear all documents from the database"""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection("documents")
            self.collection = self.client.get_or_create_collection(
                name="documents",
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"}
            )
            return True
            
        except Exception as e:
            raise Exception(f"Error clearing database: {str(e)}")
