# RAG Document Assistant

A powerful Retrieval-Augmented Generation (RAG) system that answers questions based on your uploaded documents. This application allows you to upload private or internal documents (PDFs, DOCX, TXT files) and ask questions to get AI-powered answers with source citations.

## Features

- 📄 **Multi-format Support**: Upload PDF, DOCX, and TXT files
- 🔍 **Smart Search**: Advanced semantic search using sentence transformers
- 🤖 **AI-Powered Answers**: Uses OpenAI GPT models for intelligent responses
- 📚 **Source Citations**: Every answer includes source references with similarity scores
- 🌐 **Modern Web Interface**: Clean, responsive UI with drag-and-drop support
- ⚡ **Fast Processing**: Efficient document chunking and embedding
- 💾 **Persistent Storage**: Vector database for document storage and retrieval
- 📊 **Real-time Statistics**: Track document count, chunks, and system status

## Architecture

The system consists of several key components:

1. **Document Processor**: Extracts text from various file formats and chunks it appropriately
2. **Embedding System**: Creates vector embeddings using sentence transformers
3. **Vector Database**: ChromaDB for efficient similarity search and storage
4. **RAG Pipeline**: Retrieves relevant documents and generates answers using OpenAI
5. **Web Interface**: FastAPI backend with modern HTML frontend

## Installation

### Prerequisites

- Python 3.8 or higher
- OpenAI API key (for answer generation)

### Setup Steps

1. **Clone or download the project** to your local directory

2. **Create a virtual environment**:
   ```bash
   python -m venv rag_env
   
   # Windows
   rag_env\Scripts\activate
   
   # Mac/Linux
   source rag_env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   - Copy `.env.example` to `.env`
   - Edit `.env` and add your OpenAI API key:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` file:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

5. **Run the application**:
   
   **Option 1: FastAPI Web Server**
   ```bash
   python main.py
   ```
   Then open http://localhost:8000 in your browser
   
   **Option 2: Streamlit Interface**
   ```bash
   streamlit run app.py
   ```
   Then open the URL provided in your terminal

## Usage

### 1. Upload Documents

- Navigate to the web interface
- Drag and drop files or click to browse
- Supported formats: PDF, DOCX, TXT (max 50MB per file)
- The system will automatically process and index your documents

### 2. Ask Questions

- Type your question in the query box
- The system will:
  - Search for relevant document chunks
  - Generate an AI-powered answer
  - Provide source citations with similarity scores
  - Show which documents and chunks were used

### 3. Manage Documents

- View all uploaded documents in the documents list
- Delete individual documents
- Clear all documents at once
- Generate document summaries

## Configuration

### Environment Variables

Edit the `.env` file to configure the system:

```bash
# OpenAI API Key (required for answer generation)
OPENAI_API_KEY=your_openai_api_key_here

# Embedding Model
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Vector Database Storage
CHROMA_PERSIST_DIRECTORY=./chroma_db

# File Upload Settings
MAX_FILE_SIZE=50MB
ALLOWED_EXTENSIONS=pdf,docx,txt

# Application Settings
DEBUG=True
HOST=localhost
PORT=8000
```

### Advanced Configuration

You can modify `config.py` for more advanced settings:

- `CHUNK_SIZE`: Number of tokens per document chunk (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `MAX_RETRIEVED_DOCS`: Maximum documents to retrieve (default: 5)
- `TEMPERATURE`: OpenAI generation temperature (default: 0.1)

## API Endpoints

The FastAPI server provides the following endpoints:

### Document Management
- `POST /upload` - Upload and process a document
- `GET /documents` - List all uploaded documents
- `DELETE /documents/{document_id}` - Delete a specific document
- `DELETE /clear` - Clear all documents

### Query and Analysis
- `POST /query` - Ask a question about uploaded documents
- `GET /documents/{document_id}/summary` - Get document summary
- `GET /stats` - Get database statistics and configuration status

### System
- `GET /health` - Health check endpoint
- `GET /` - Web interface

## File Structure

```
RAG/
├── main.py                 # FastAPI web server
├── app.py                  # Streamlit alternative interface
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
├── src/
│   ├── __init__.py
│   ├── document_processor.py  # Document text extraction and chunking
│   ├── vector_database.py     # ChromaDB vector storage
│   └── rag_pipeline.py        # RAG retrieval and generation
├── templates/
│   └── index.html         # Web interface HTML
├── uploads/               # Temporary file storage
├── static/               # Static assets
└── chroma_db/           # Vector database storage (created automatically)
```

## How It Works

1. **Document Processing**:
   - Files are uploaded and saved temporarily
   - Text is extracted using appropriate libraries (PyPDF2, python-docx)
   - Text is chunked into manageable pieces with overlap

2. **Embedding Creation**:
   - Each chunk is converted to a vector embedding
   - Uses sentence transformers for semantic understanding
   - Embeddings are stored in ChromaDB with metadata

3. **Query Processing**:
   - User question is converted to embedding
   - Similarity search finds relevant document chunks
   - Retrieved chunks are formatted as context

4. **Answer Generation**:
   - Context and question are sent to OpenAI
   - AI generates answer based only on provided context
   - Sources are cited with similarity scores

## Troubleshooting

### Common Issues

1. **"OpenAI API not configured" error**:
   - Ensure you have a valid OpenAI API key in your `.env` file
   - Check that the API key has sufficient credits

2. **File upload fails**:
   - Check file size (max 50MB)
   - Verify file format is supported
   - Ensure file is not corrupted

3. **No relevant documents found**:
   - Upload more documents related to your question
   - Try rephrasing your question
   - Check that documents were processed successfully

4. **Memory errors**:
   - Reduce chunk size in config.py
   - Process smaller files initially
   - Ensure sufficient system RAM

### Performance Tips

- For large document collections, consider using a more powerful embedding model
- Adjust `MAX_RETRIEVED_DOCS` based on your needs
- Use SSD storage for better ChromaDB performance
- Monitor OpenAI API usage to manage costs

## Security Considerations

- Documents are stored locally in the ChromaDB directory
- OpenAI API calls include document content - ensure compliance with your data policies
- Uploaded files are temporarily stored and should be cleaned up regularly
- Consider adding authentication for production deployments

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is provided as-is for educational and development purposes. Please ensure compliance with OpenAI's terms of service and any relevant data protection regulations when using with sensitive documents.

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the configuration settings
3. Verify all dependencies are installed correctly
4. Check system logs for detailed error messages
