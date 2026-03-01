from llama_index.core import SimpleDirectoryReader
import os

def load_resumes(limit=30):
    """Load resume documents from the data/resumes directory"""
    resume_dir = "./data/resumes"
    
    # Use SimpleDirectoryReader to load PDF and other document formats
    docs = SimpleDirectoryReader(
        input_dir=resume_dir,
        recursive=True
    ).load_data()
    
    print(f"Loaded {len(docs)} resume documents")
    
    return docs[:limit]
