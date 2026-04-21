import os
import uuid
from typing import List, Dict, Any
from pathlib import Path
import PyPDF2
from docx import Document
import tiktoken
from sentence_transformers import SentenceTransformer
import numpy as np
from config import Config

class DocumentProcessor:
    def __init__(self):
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
        return text
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
            except Exception as e:
                raise Exception(f"Error reading TXT: {str(e)}")
        except Exception as e:
            raise Exception(f"Error reading TXT: {str(e)}")
    
    def extract_text(self, file_path: str) -> str:
        """Extract text based on file extension"""
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_extension == '.docx':
            return self.extract_text_from_docx(file_path)
        elif file_extension == '.txt':
            return self.extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks based on token count"""
        chunks = []
        tokens = self.tokenizer.encode(text)
        
        for i in range(0, len(tokens), Config.CHUNK_SIZE - Config.CHUNK_OVERLAP):
            chunk_tokens = tokens[i:i + Config.CHUNK_SIZE]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
        
        return chunks
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a list of texts"""
        try:
            embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
            return embeddings.tolist()
        except Exception as e:
            raise Exception(f"Error creating embeddings: {str(e)}")
    
    def process_document(self, file_path: str, document_id: str = None) -> Dict[str, Any]:
        """Process a document and return chunks with embeddings"""
        if document_id is None:
            document_id = str(uuid.uuid4())
        
        # Extract text
        text = self.extract_text(file_path)
        
        # Create chunks
        chunks = self.chunk_text(text)
        
        # Create embeddings
        embeddings = self.create_embeddings(chunks)
        
        # Prepare document data
        document_data = {
            'document_id': document_id,
            'file_name': os.path.basename(file_path),
            'file_path': file_path,
            'chunks': [],
            'metadata': {
                'total_chunks': len(chunks),
                'file_size': os.path.getsize(file_path),
                'file_type': Path(file_path).suffix.lower()
            }
        }
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_data = {
                'chunk_id': f"{document_id}_chunk_{i}",
                'document_id': document_id,
                'chunk_index': i,
                'text': chunk,
                'embedding': embedding,
                'metadata': {
                    'chunk_size': len(chunk),
                    'token_count': len(self.tokenizer.encode(chunk))
                }
            }
            document_data['chunks'].append(chunk_data)
        
        return document_data
    
    def validate_file(self, file_path: str) -> bool:
        """Validate if file is supported and within size limits"""
        if not os.path.exists(file_path):
            return False
        
        file_size = os.path.getsize(file_path)
        if file_size > Config.MAX_FILE_SIZE:
            return False
        
        file_extension = Path(file_path).suffix.lower()
        if file_extension not in Config.ALLOWED_EXTENSIONS:
            return False
        
        return True
