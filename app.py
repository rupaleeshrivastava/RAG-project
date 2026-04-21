"""
Alternative Streamlit interface for the RAG Document Assistant
This provides a simpler web interface using Streamlit
"""

import streamlit as st
import os
import tempfile
from config import Config
from src.document_processor import DocumentProcessor
from src.rag_pipeline import RAGPipeline

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = []
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()

def main():
    st.title("📄 RAG Document Assistant")
    st.markdown("Upload documents and ask questions to get AI-powered answers based on your content.")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Check OpenAI configuration
        config_status = st.session_state.rag_pipeline.is_configured()
        
        if config_status['openai_configured']:
            st.success("✅ OpenAI API configured")
        else:
            st.warning("⚠️ OpenAI API not configured")
            st.info("Please set OPENAI_API_KEY in your .env file")
        
        st.header("Statistics")
        try:
            stats = st.session_state.rag_pipeline.vector_db.get_stats()
            st.metric("Total Documents", stats['total_documents'])
            st.metric("Total Chunks", stats['total_chunks'])
        except Exception as e:
            st.error(f"Error loading stats: {e}")
        
        st.header("Actions")
        if st.button("Clear Database", type="secondary"):
            try:
                st.session_state.rag_pipeline.vector_db.clear_database()
                st.session_state.documents_processed = []
                st.success("Database cleared successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error clearing database: {e}")
    
    # Main content area
    tab1, tab2 = st.tabs(["📁 Document Upload", "❓ Ask Questions"])
    
    with tab1:
        st.header("Upload Documents")
        st.markdown("Upload PDF, DOCX, or TXT files to add them to the knowledge base.")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT (Max 50MB per file)"
        )
        
        if uploaded_files:
            st.subheader("Processing Files...")
            
            doc_processor = DocumentProcessor()
            
            for uploaded_file in uploaded_files:
                # Create temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_file_path = tmp_file.name
                
                try:
                    # Process document
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        document_data = doc_processor.process_document(tmp_file_path)
                        
                        # Add to vector database
                        document_id = st.session_state.rag_pipeline.vector_db.add_document(document_data)
                        
                        st.session_state.documents_processed.append({
                            'name': uploaded_file.name,
                            'id': document_id,
                            'chunks': len(document_data['chunks'])
                        })
                        
                        st.success(f"✅ {uploaded_file.name} processed successfully!")
                        st.info(f"📊 Generated {len(document_data['chunks'])} chunks")
                
                except Exception as e:
                    st.error(f"❌ Error processing {uploaded_file.name}: {e}")
                
                finally:
                    # Clean up temporary file
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)
        
        # Display processed documents
        if st.session_state.documents_processed:
            st.subheader("Processed Documents")
            for doc in st.session_state.documents_processed:
                with st.expander(f"📄 {doc['name']}"):
                    st.write(f"Document ID: {doc['id']}")
                    st.write(f"Chunks: {doc['chunks']}")
                    
                    # Add summary button
                    if st.button(f"Get Summary", key=f"summary_{doc['id']}"):
                        try:
                            with st.spinner("Generating summary..."):
                                summary = st.session_state.rag_pipeline.get_document_summary(doc['id'])
                                st.write(summary['summary'])
                        except Exception as e:
                            st.error(f"Error generating summary: {e}")
    
    with tab2:
        st.header("Ask Questions")
        st.markdown("Ask questions about your uploaded documents.")
        
        # Check if documents are available
        if not st.session_state.documents_processed:
            st.warning("⚠️ No documents uploaded yet. Please upload documents in the 'Document Upload' tab first.")
            return
        
        # Question input
        question = st.text_input(
            "Enter your question:",
            placeholder="e.g., What are the main points discussed in the documents?",
            key="question_input"
        )
        
        if st.button("Ask Question", type="primary") and question:
            if not config_status['openai_configured']:
                st.error("❌ OpenAI API not configured. Please set OPENAI_API_KEY in your .env file.")
                return
            
            with st.spinner("🤔 Thinking..."):
                try:
                    result = st.session_state.rag_pipeline.answer_question(question)
                    
                    # Display answer
                    st.subheader("💡 Answer")
                    st.write(result['answer'])
                    
                    # Display sources
                    if result['sources']:
                        st.subheader("📚 Sources")
                        for i, source in enumerate(result['sources'], 1):
                            with st.expander(f"Source {i}: {source['file_name']}"):
                                st.write(f"**File:** {source['file_name']}")
                                st.write(f"**Chunk:** {source['chunk_index'] + 1}")
                                st.write(f"**Similarity:** {source['similarity']:.3f}")
                                st.write(f"**Snippet:** {source['snippet']}")
                    
                    st.info(f"📊 Retrieved {result['num_documents_retrieved']} document chunks to answer your question.")
                
                except Exception as e:
                    st.error(f"❌ Error processing question: {e}")
        
        # Example questions
        st.subheader("Example Questions")
        example_questions = [
            "What are the main topics covered in the documents?",
            "Summarize the key findings",
            "What are the important dates mentioned?",
            "What policies or procedures are outlined?",
            "What are the conclusions or recommendations?"
        ]
        
        for q in example_questions:
            if st.button(q, key=f"example_{q}"):
                st.session_state.question_input = q
                st.rerun()

if __name__ == "__main__":
    main()
