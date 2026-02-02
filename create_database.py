from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os
import glob

load_dotenv()

DATA_PATH = "data"
DB_PATH = "vectorstore/db_faiss"

def create_vector_db():
    pdf_files = glob.glob(os.path.join(DATA_PATH, "*.pdf"))
    
    if not pdf_files:
        print("No PDF found")
        return

    #Load the first PDF found
    pdf_file_path = pdf_files[0]
    print(f"Loading: {pdf_file_path}")
    loader = PyPDFLoader(pdf_file_path)
    documents = loader.load()
    
    # Split the text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)

    #embed chunks
    embeddings = OpenAIEmbeddings()
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)
    print(f"Database saved to {DB_PATH}")

if __name__ == "__main__":
    create_vector_db()