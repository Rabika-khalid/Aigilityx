from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
import os
import uuid
from datetime import datetime
import PyPDF2
import docx
import pandas as pd
import json
from src.models.user import db
from src.models.simple_models import SimpleCustomGPT, SimpleDocument, SimpleKnowledgeChunk
from src.services.ai_service import ai_service

simple_custom_gpt_bp = Blueprint('simple_custom_gpt', __name__)

# Allowed file extensions
ALLOWED_EXTENSIONS = {
    'txt', 'md', 'rtf', 'pdf', 'docx', 'doc', 
    'xlsx', 'csv', 'html', 'xml', 'py', 'js', 
    'json', 'yaml', 'yml'
}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_file(file_path, file_type):
    """Extract text content from various file types"""
    try:
        if file_type == 'txt' or file_type == 'md' or file_type == 'rtf':
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        
        elif file_type == 'pdf':
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text
        
        elif file_type == 'docx':
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        
        elif file_type == 'xlsx':
            df = pd.read_excel(file_path)
            return df.to_string()
        
        elif file_type == 'csv':
            df = pd.read_csv(file_path)
            return df.to_string()
        
        elif file_type in ['html', 'xml']:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        
        elif file_type in ['py', 'js', 'json', 'yaml', 'yml']:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        
        else:
            return "Unsupported file type"
    
    except Exception as e:
        return f"Error extracting text: {str(e)}"

def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        if end > text_length:
            end = text_length
        
        chunk = text[start:end]
        
        # Try to break at sentence boundaries
        if end < text_length:
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            break_point = max(last_period, last_newline)
            
            if break_point > start + chunk_size // 2:
                chunk = text[start:break_point + 1]
                end = break_point + 1
        
        chunks.append(chunk.strip())
        start = end - overlap
        
        if start >= text_length:
            break
    
    return chunks

@simple_custom_gpt_bp.route('/custom-gpts', methods=['GET'])
def get_custom_gpts():
    """Get all custom GPTs for a user"""
    user_id = request.args.get('user_id', 1)
    
    gpts = SimpleCustomGPT.query.filter_by(user_id=user_id, is_active=True).all()
    return jsonify([gpt.to_dict() for gpt in gpts])

@simple_custom_gpt_bp.route('/custom-gpts', methods=['POST'])
def create_custom_gpt():
    """Create a new custom GPT"""
    data = request.get_json()
    
    if not data or not data.get('name'):
        return jsonify({'error': 'Name is required'}), 400
    
    user_id = data.get('user_id', 1)
    
    custom_gpt = SimpleCustomGPT(
        user_id=user_id,
        name=data['name'],
        description=data.get('description', ''),
        instructions=data.get('instructions', ''),
        api_provider=data.get('api_provider', 'openai')
    )
    
    db.session.add(custom_gpt)
    db.session.commit()
    
    return jsonify(custom_gpt.to_dict()), 201

@simple_custom_gpt_bp.route('/custom-gpts/<int:gpt_id>', methods=['GET'])
def get_custom_gpt(gpt_id):
    """Get a specific custom GPT"""
    gpt = SimpleCustomGPT.query.get_or_404(gpt_id)
    return jsonify(gpt.to_dict())

@simple_custom_gpt_bp.route('/custom-gpts/<int:gpt_id>/upload', methods=['POST'])
def upload_file(gpt_id):
    """Upload a file to a custom GPT"""
    gpt = SimpleCustomGPT.query.get_or_404(gpt_id)
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    # Generate unique filename
    original_filename = file.filename
    file_extension = original_filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}.{file_extension}"
    
    # Save file
    file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(file_path)
    
    # Get file size
    file_size = os.path.getsize(file_path)
    
    # Create document record
    document = SimpleDocument(
        gpt_id=gpt_id,
        filename=unique_filename,
        original_filename=original_filename,
        file_type=file_extension,
        file_size=file_size,
        file_path=file_path,
        processed_status='pending'
    )
    
    db.session.add(document)
    db.session.commit()
    
    # Process file
    try:
        # Extract text
        text_content = extract_text_from_file(file_path, file_extension)
        
        if text_content.startswith("Error"):
            document.processed_status = 'failed'
            document.processing_error = text_content
            db.session.commit()
            return jsonify({'error': text_content}), 500
        
        # Chunk text
        chunks = chunk_text(text_content)
        
        # Create knowledge chunks
        for i, chunk in enumerate(chunks):
            knowledge_chunk = SimpleKnowledgeChunk(
                doc_id=document.id,
                content=chunk,
                chunk_index=i
            )
            knowledge_chunk.set_metadata({
                'filename': original_filename,
                'file_type': file_extension,
                'chunk_length': len(chunk)
            })
            db.session.add(knowledge_chunk)
        
        document.processed_status = 'completed'
        db.session.commit()
        
        return jsonify({
            'message': 'File uploaded and processed successfully',
            'document': document.to_dict(),
            'chunks_created': len(chunks)
        }), 201
    
    except Exception as e:
        document.processed_status = 'failed'
        document.processing_error = str(e)
        db.session.commit()
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@simple_custom_gpt_bp.route('/custom-gpts/<int:gpt_id>/documents', methods=['GET'])
def get_documents(gpt_id):
    """Get all documents for a custom GPT"""
    gpt = SimpleCustomGPT.query.get_or_404(gpt_id)
    documents = SimpleDocument.query.filter_by(gpt_id=gpt_id).all()
    return jsonify([doc.to_dict() for doc in documents])

@simple_custom_gpt_bp.route('/documents/<int:doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """Delete a document and its chunks"""
    document = SimpleDocument.query.get_or_404(doc_id)
    
    # Delete file from filesystem
    try:
        if os.path.exists(document.file_path):
            os.remove(document.file_path)
    except Exception as e:
        print(f"Error deleting file: {e}")
    
    # Delete chunks
    SimpleKnowledgeChunk.query.filter_by(doc_id=doc_id).delete()
    
    # Delete document
    db.session.delete(document)
    db.session.commit()
    
    return jsonify({'message': 'Document deleted successfully'})

@simple_custom_gpt_bp.route('/chat/quick', methods=['POST'])
def quick_chat():
    """Quick chat without creating a session (for testing)"""
    data = request.get_json()
    
    if not data or not data.get('message') or not data.get('gpt_id') or not data.get('api_key'):
        return jsonify({'error': 'Message, GPT ID, and API key are required'}), 400
    
    try:
        # Get custom GPT
        custom_gpt = SimpleCustomGPT.query.get_or_404(data['gpt_id'])
        
        # Get knowledge chunks for this GPT
        knowledge_chunks = []
        documents = SimpleDocument.query.filter_by(gpt_id=custom_gpt.id).all()
        
        for doc in documents:
            chunks = SimpleKnowledgeChunk.query.filter_by(doc_id=doc.id).all()
            for chunk in chunks:
                knowledge_chunks.append({
                    'id': chunk.id,
                    'doc_id': chunk.doc_id,
                    'content': chunk.content,
                    'embeddings': chunk.embeddings,
                    'metadata': chunk.get_metadata()
                })
        
        # Process query with RAG
        rag_response = ai_service.process_query_with_rag(
            query=data['message'],
            knowledge_chunks=knowledge_chunks,
            instructions=custom_gpt.instructions or "You are a helpful AI assistant.",
            api_key=data['api_key'],
            api_provider=custom_gpt.api_provider
        )
        
        return jsonify(rag_response)
        
    except Exception as e:
        return jsonify({'error': f'Failed to process message: {str(e)}'}), 500

@simple_custom_gpt_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat()})

