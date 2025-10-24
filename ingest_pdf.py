"""
Kerala Panchayat PDF Ingestion Script
This script processes the Kerala Panchayat Act PDF and creates searchable embeddings.
Run this script first to prepare your data before using the Streamlit app.
"""

import PyPDF2
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pickle
import os
import sys
from pathlib import Path

# --- macOS / multiprocessing safety settings (place near top of file) ---
import multiprocessing
import os

# Disable tokenizer parallelism and limit OpenMP / MKL threads to avoid segfaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Ensure single-thread behavior for PyTorch
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    # older torch versions may not have set_num_interop_threads
    pass

# Make spawn the start method (safe on macOS)
if __name__ == "__main__":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        # already set
        pass
# ---------------------------------------------------------------------


class PDFIngestor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize PDF ingestion system
        
        Args:
            model_name: Sentence transformer model for embeddings
        """
        # Check device availability
        # Force CPU-only on macOS for stability (avoid faiss/torch GPU issues)
        self.device = 'cpu'

        print(f"🚀 Using device: {self.device.upper()}")
        
        # Initialize models
        print("📥 Loading embedding model...")
        self.embedding_model = SentenceTransformer(model_name, device=self.device)
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Larger chunks for legal documents
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.chunks = []
        self.index = None
        print("✅ Ingestion system initialized")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF with error handling
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Extracted text content
        """
        print(f"📄 Extracting text from: {pdf_path}")
        text = ""
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                print(f"📚 Total pages: {total_pages}")
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():  # Only add non-empty pages
                            text += f"\n--- Page {page_num} ---\n{page_text}\n"
                        
                        # Progress indicator
                        if page_num % 10 == 0:
                            print(f"   📖 Processed {page_num}/{total_pages} pages...")
                            
                    except Exception as e:
                        print(f"⚠️ Warning: Could not extract text from page {page_num}: {e}")
                        continue
                        
        except Exception as e:
            raise ValueError(f"❌ Error reading PDF file: {e}")
        
        if not text.strip():
            raise ValueError("❌ No text extracted from PDF")
        
        print(f"📝 Successfully extracted {len(text):,} characters from {total_pages} pages")
        return text
    
    def chunk_text(self, text: str) -> list:
        """
        Split text into manageable chunks
        
        Args:
            text: Full text content
            
        Returns:
            List of text chunks
        """
        print("✂️ Splitting text into chunks...")
        chunks = self.text_splitter.split_text(text)
        
        # Filter out very short chunks
        chunks = [chunk for chunk in chunks if len(chunk.strip()) > 50]
        
        print(f"📦 Created {len(chunks)} chunks")
        
        # Show sample chunk
        if chunks:
            print(f"📄 Sample chunk (first 200 chars): {chunks[0][:200]}...")
        
        return chunks
    
    def create_embeddings(self, chunks: list) -> np.ndarray:
        """
        Generate embeddings for text chunks safely on macOS (CPU-only, single-threaded).
        """
        print("🧠 Generating embeddings...")

        batch_size = 2  # very small on macOS; increase if stable
        all_embeddings = []

        # Keep imports local so script can still run if psutil not installed
        try:
            import psutil
            show_memory = True
        except Exception:
            show_memory = False

        try:
            # Encode in small batches serially
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]

                # Use CPU and avoid heavy progress bars / multiprocessing internals
                batch_embeddings = self.embedding_model.encode(
                    batch,
                    show_progress_bar=False,  # avoid tqdm multiprocessing/threads
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    device="cpu",
                )

                all_embeddings.append(batch_embeddings)

                processed = min(i + batch_size, len(chunks))
                if show_memory:
                    mem_pct = psutil.virtual_memory().percent
                    print(f"   🔄 Processed {processed}/{len(chunks)} chunks — Memory used: {mem_pct}%")
                else:
                    print(f"   🔄 Processed {processed}/{len(chunks)} chunks")

            # Combine
            embeddings = np.vstack(all_embeddings)
            print(f"✅ Generated embeddings shape: {embeddings.shape}")
            return embeddings

        except Exception as e:
            print(f"❌ Embedding generation failed: {e}")
            # re-raise so caller can handle/log
            raise


    
    def create_faiss_index(self, embeddings: np.ndarray):
        """
        Create FAISS index (CPU-only for macOS stability).
        """
        print("🔍 Creating FAISS search index...")

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))

        print("💻 Using CPU-only FAISS index")
        print(f"📊 Index created with {self.index.ntotal} vectors")

    
    def save_index_and_chunks(self, index_path: str, chunks_path: str):
        """
        Save FAISS index and chunks to disk
        
        Args:
            index_path: Path to save FAISS index
            chunks_path: Path to save text chunks
        """
        print("💾 Saving index and chunks...")
        
        try:
            # Convert GPU index to CPU before saving if necessary
            if hasattr(self.index, 'index'):  # GPU index
                cpu_index = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(cpu_index, index_path)
                print("🔄 Converted GPU index to CPU for saving")
            else:  # CPU index
                faiss.write_index(self.index, index_path)
            
            # Save chunks
            with open(chunks_path, 'wb') as f:
                pickle.dump(self.chunks, f)
            
            print(f"✅ Files saved successfully:")
            print(f"   📁 FAISS Index: {index_path}")
            print(f"   📁 Text Chunks: {chunks_path}")
            print(f"   📊 Total chunks: {len(self.chunks)}")
            
        except Exception as e:
            print(f"❌ Error saving files: {e}")
            raise
    
    def ingest_pdf(self, pdf_path: str, index_path: str = "kerala_panchayat_index.bin", 
                   chunks_path: str = "kerala_chunks.pkl"):
        """
        Complete PDF ingestion pipeline
        
        Args:
            pdf_path: Path to PDF file
            index_path: Path to save FAISS index
            chunks_path: Path to save text chunks
        """
        try:
            # Step 1: Extract text
            text = self.extract_text_from_pdf(pdf_path)
            
            # Step 2: Chunk text
            self.chunks = self.chunk_text(text)
            
            # Step 3: Generate embeddings
            embeddings = self.create_embeddings(self.chunks)
            
            # Step 4: Create FAISS index
            self.create_faiss_index(embeddings)
            
            # Step 5: Save everything
            self.save_index_and_chunks(index_path, chunks_path)
            
            # Cleanup GPU memory
            if self.device == 'cuda':
                torch.cuda.empty_cache()
                print("🧹 GPU memory cleared")
            
            print("\n🎉 PDF INGESTION COMPLETED SUCCESSFULLY!")
            print(f"📊 Summary:")
            print(f"   • Document: {os.path.basename(pdf_path)}")
            print(f"   • Total chunks: {len(self.chunks)}")
            print(f"   • Embedding dimension: {embeddings.shape[1]}")
            print(f"   • Device used: {self.device.upper()}")
            print(f"   • Index file: {index_path}")
            print(f"   • Chunks file: {chunks_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ Ingestion failed: {e}")
            return False

def find_pdf_files(directory: str = ".") -> list:
    """Find PDF files in the given directory"""
    pdf_files = []
    for file in os.listdir(directory):
        if file.lower().endswith('.pdf'):
            pdf_files.append(file)
    return pdf_files

def main():
    """Main function to run multi-PDF ingestion"""
    print("🏛️ KERALA PANCHAYAT MULTI-PDF INGESTION SYSTEM")
    print("=" * 60)

    # Search inside "pdfs" folder
    pdf_folder = "pdfs"
    pdf_files = find_pdf_files(pdf_folder)

    if not pdf_files:
        print(f"❌ No PDF files found inside '{pdf_folder}/' folder")
        return

    print(f"📁 Found {len(pdf_files)} PDF files:")
    for i, file in enumerate(pdf_files, 1):
        print(f"   {i}. {file}")

    index_path = "kerala_panchayat_index.bin"
    chunks_path = "kerala_chunks.pkl"

    # Ask before overwriting
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        overwrite = input(f"\n⚠️ Files already exist:\n- {index_path}\n- {chunks_path}\nOverwrite? (y/n): ").lower()
        if overwrite != 'y':
            print("🚫 Ingestion cancelled")
            return

    # Initialize ingestor
    ingestor = PDFIngestor()

    # Combine text from all PDFs
    combined_text = ""
    for pdf_file in pdf_files:
        try:
            pdf_path = os.path.join(pdf_folder, pdf_file)
            print(f"\n📖 Processing {pdf_file}...")
            text = ingestor.extract_text_from_pdf(pdf_path)
            combined_text += f"\n\n===== {pdf_file} =====\n{text}"
        except Exception as e:
            print(f"⚠️ Skipping {pdf_file} due to error: {e}")

    if not combined_text.strip():
        print("❌ No text extracted from any PDFs. Aborting.")
        return

    # Continue with normal pipeline
    ingestor.chunks = ingestor.chunk_text(combined_text)
    embeddings = ingestor.create_embeddings(ingestor.chunks)
    ingestor.create_faiss_index(embeddings)
    ingestor.save_index_and_chunks(index_path, chunks_path)

    if ingestor.device == 'cuda':
        torch.cuda.empty_cache()
        print("🧹 GPU memory cleared")

    print("\n🎉 MULTI-PDF INGESTION COMPLETED SUCCESSFULLY!")
    print(f"📊 Summary:")
    print(f"   • PDFs processed: {len(pdf_files)}")
    print(f"   • Total chunks: {len(ingestor.chunks)}")
    print(f"   • Embedding dimension: {embeddings.shape[1]}")
    print(f"   • Device used: {ingestor.device.upper()}")
    print(f"   • Index file: {index_path}")
    print(f"   • Chunks file: {chunks_path}")
    print("\n✅ READY TO USE STREAMLIT APP!")
    print("Run the following command:")
    print("streamlit run streamlit_app.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Process interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()