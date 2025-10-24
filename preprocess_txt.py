"""
Generate FAISS index and chunks from Kerala Panchayat PDF documents
"""

import os
import pickle
import logging
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import PyPDF2

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from a PDF file
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text from PDF
    """
    try:
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            total_pages = len(pdf_reader.pages)
            logger.info(f"Processing {total_pages} pages from {os.path.basename(pdf_path)}")
            
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        
        logger.info(f"Extracted {len(text)} characters from {os.path.basename(pdf_path)}")
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
        raise


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks
    
    Args:
        text: Text to chunk
        chunk_size: Size of each chunk in words
        overlap: Number of overlapping words between chunks
        
    Returns:
        List of text chunks
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    
    logger.info(f"Created {len(chunks)} chunks")
    return chunks


def process_pdfs(pdf_dir: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Process all PDFs in a directory
    
    Args:
        pdf_dir: Directory containing PDF files
        chunk_size: Size of each chunk in words
        overlap: Number of overlapping words between chunks
        
    Returns:
        List of text chunks from all PDFs
    """
    all_chunks = []
    pdf_path = Path(pdf_dir)
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")
    
    pdf_files = list(pdf_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")
    
    logger.info(f"Found {len(pdf_files)} PDF files to process")
    
    for pdf_file in pdf_files:
        logger.info(f"\nProcessing {pdf_file.name}...")
        text = extract_text_from_pdf(str(pdf_file))
        chunks = chunk_text(text, chunk_size, overlap)
        all_chunks.extend(chunks)
        logger.info(f"Total chunks so far: {len(all_chunks)}")
    
    return all_chunks


def build_faiss_index(chunks: List[str], model_name: str = 'all-MiniLM-L6-v2') -> tuple:
    """
    Build FAISS index from text chunks
    
    Args:
        chunks: List of text chunks
        model_name: Name of the sentence transformer model
        
    Returns:
        Tuple of (faiss_index, embedding_model)
    """
    logger.info(f"\nLoading embedding model: {model_name}")
    
    # Detect device
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    except ImportError:
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    embedding_model = SentenceTransformer(model_name, device=device)
    
    logger.info(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = embedding_model.encode(chunks, show_progress_bar=True, batch_size=32)
    embeddings = embeddings.astype('float32')
    
    # Normalize for cosine similarity
    logger.info("Normalizing embeddings...")
    faiss.normalize_L2(embeddings)
    
    # Create FAISS index
    logger.info("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
    index.add(embeddings)
    
    logger.info(f"FAISS index built with {index.ntotal} vectors of dimension {dimension}")
    return index, embedding_model


def generate_index_files(
    pdf_dir: str,
    output_index: str = "kerala_panchayat_index.bin",
    output_chunks: str = "kerala_chunks.pkl",
    chunk_size: int = 500,
    overlap: int = 50,
    model_name: str = 'all-MiniLM-L6-v2'
):
    """
    Generate FAISS index and chunks pickle file from PDFs
    
    Args:
        pdf_dir: Directory containing PDF files
        output_index: Output path for FAISS index
        output_chunks: Output path for chunks pickle
        chunk_size: Size of each chunk in words
        overlap: Number of overlapping words between chunks
        model_name: Sentence transformer model name
    """
    try:
        logger.info("=" * 70)
        logger.info("Kerala Panchayat Index Generation")
        logger.info("=" * 70)
        
        # Step 1: Process PDFs
        logger.info("\nStep 1: Processing PDF files...")
        chunks = process_pdfs(pdf_dir, chunk_size, overlap)
        logger.info(f"Total chunks created: {len(chunks)}")
        
        # Step 2: Build FAISS index
        logger.info("\nStep 2: Building FAISS index...")
        index, embedding_model = build_faiss_index(chunks, model_name)
        
        # Step 3: Save files
        logger.info("\nStep 3: Saving files...")
        
        # Save FAISS index
        logger.info(f"Saving FAISS index to {output_index}...")
        faiss.write_index(index, output_index)
        
        # Save chunks
        logger.info(f"Saving chunks to {output_chunks}...")
        with open(output_chunks, 'wb') as f:
            pickle.dump(chunks, f)
        
        # Verify files
        logger.info("\nVerifying generated files...")
        index_size = os.path.getsize(output_index) / (1024 * 1024)  # MB
        chunks_size = os.path.getsize(output_chunks) / (1024 * 1024)  # MB
        
        logger.info(f"✓ {output_index} created ({index_size:.2f} MB)")
        logger.info(f"✓ {output_chunks} created ({chunks_size:.2f} MB)")
        
        logger.info("\n" + "=" * 70)
        logger.info("Index generation completed successfully!")
        logger.info("=" * 70)
        logger.info(f"\nGenerated files:")
        logger.info(f"  - FAISS Index: {output_index}")
        logger.info(f"  - Chunks: {output_chunks}")
        logger.info(f"  - Total documents processed: {len(chunks)}")
        logger.info(f"  - Index dimension: {index.d}")
        
    except Exception as e:
        logger.error(f"\nError during index generation: {e}")
        raise


if __name__ == "__main__":
    # Configuration
    PDF_DIRECTORY = "pdfs"  # Change this to your PDF directory
    OUTPUT_INDEX = "kerala_panchayat_index.bin"
    OUTPUT_CHUNKS = "kerala_chunks.pkl"
    CHUNK_SIZE = 500  # words per chunk
    OVERLAP = 50  # overlapping words
    MODEL_NAME = 'all-MiniLM-L6-v2'
    
    # Generate the index files
    generate_index_files(
        pdf_dir=PDF_DIRECTORY,
        output_index=OUTPUT_INDEX,
        output_chunks=OUTPUT_CHUNKS,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP,
        model_name=MODEL_NAME
    )
    