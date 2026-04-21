import os
from typing import List, Dict, Any, Optional
from openai import OpenAI
from config import Config
from src.vector_database import VectorDatabase

class RAGPipeline:
    def __init__(self):
        self.vector_db = VectorDatabase()
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY) if Config.OPENAI_API_KEY else None
        
        # System prompt for the RAG assistant
        self.system_prompt = """You are a helpful AI assistant that answers questions based on the provided document context. 

Your task is to:
1. Carefully analyze the provided context from the documents
2. Answer the user's question based ONLY on the information in the context
3. If the context doesn't contain enough information to answer the question, say so clearly
4. Provide accurate, concise answers with citations to the source documents when possible
5. Do not make up information or use external knowledge beyond the provided context

Context information:
{context}

User Question: {question}

Please provide a comprehensive answer based on the context above."""
    
    def retrieve_relevant_docs(self, query: str, n_results: int = None) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query"""
        try:
            results = self.vector_db.search_documents(query, n_results)
            return results
        except Exception as e:
            raise Exception(f"Error retrieving documents: {str(e)}")
    
    def format_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Format search results into context for the LLM"""
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            context_part = f"""
Document {i}:
Source: {result['metadata']['file_name']} (Chunk {result['metadata']['chunk_index'] + 1})
Content: {result['text']}
Similarity Score: {result['similarity']:.3f}
"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def generate_answer(self, question: str, context: str) -> str:
        """Generate answer using OpenAI"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        try:
            # Format the prompt
            formatted_prompt = self.system_prompt.format(
                context=context,
                question=question
            )
            
            # Generate response
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": formatted_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=Config.TEMPERATURE,
                max_tokens=1500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            raise Exception(f"Error generating answer: {str(e)}")
    
    def answer_question(self, question: str, n_results: int = None) -> Dict[str, Any]:
        """Complete RAG pipeline to answer a question"""
        try:
            # Retrieve relevant documents
            search_results = self.retrieve_relevant_docs(question, n_results)
            
            if not search_results:
                return {
                    'answer': "I couldn't find any relevant information in the uploaded documents to answer your question.",
                    'sources': [],
                    'context_used': False
                }
            
            # Format context
            context = self.format_context(search_results)
            
            # Generate answer
            answer = self.generate_answer(question, context)
            
            # Prepare sources information
            sources = []
            for result in search_results:
                source_info = {
                    'file_name': result['metadata']['file_name'],
                    'chunk_index': result['metadata']['chunk_index'],
                    'similarity': result['similarity'],
                    'snippet': result['text'][:200] + "..." if len(result['text']) > 200 else result['text']
                }
                sources.append(source_info)
            
            return {
                'answer': answer,
                'sources': sources,
                'context_used': True,
                'num_documents_retrieved': len(search_results)
            }
            
        except Exception as e:
            raise Exception(f"Error in RAG pipeline: {str(e)}")
    
    def get_document_summary(self, document_id: str) -> Dict[str, Any]:
        """Get a summary of a specific document"""
        try:
            # Get all chunks for the document
            chunks = self.vector_db.get_document_by_id(document_id)
            
            if not chunks:
                return {'error': 'Document not found'}
            
            # Combine all text from the document
            full_text = "\n".join([chunk['text'] for chunk in chunks])
            
            # Generate summary
            if self.client:
                summary_prompt = f"""Please provide a concise summary of the following document text. 
Focus on the main topics, key points, and overall content.

Document text:
{full_text[:4000]}  # Limit to first 4000 chars for token limits

Summary:"""
                
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "user", "content": summary_prompt}
                    ],
                    temperature=0.3,
                    max_tokens=500
                )
                
                summary = response.choices[0].message.content
            else:
                summary = "Summary generation requires OpenAI API key."
            
            return {
                'document_id': document_id,
                'file_name': chunks[0]['metadata']['file_name'],
                'total_chunks': len(chunks),
                'summary': summary
            }
            
        except Exception as e:
            raise Exception(f"Error generating document summary: {str(e)}")
    
    def search_and_answer(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Search documents and provide answer with metadata"""
        try:
            # Get search results
            search_results = self.retrieve_relevant_docs(query, max_results)
            
            # Get answer
            answer_result = self.answer_question(query, max_results)
            
            # Combine search results with answer
            return {
                'query': query,
                'answer': answer_result['answer'],
                'sources': answer_result['sources'],
                'search_results': search_results,
                'context_used': answer_result['context_used'],
                'num_documents_retrieved': answer_result['num_documents_retrieved']
            }
            
        except Exception as e:
            raise Exception(f"Error in search and answer: {str(e)}")
    
    def is_configured(self) -> Dict[str, bool]:
        """Check if the pipeline is properly configured"""
        return {
            'openai_configured': bool(Config.OPENAI_API_KEY),
            'vector_db_available': True,
            'embedding_model_available': True
        }
