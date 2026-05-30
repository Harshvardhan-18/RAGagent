from pathlib import Path
from typing import List,Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader,JSONLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader

def load_docs(data_dir:str)->List[Any]:
    """ Loads documents from the specified directory and converts them to langchain format
    Supported file formats are: PDF, TXT, CSV, JSON, DOCX, XLSX
    ."""

    data_path=Path(data_dir).resolve()
    print(f"Data path: {data_path}")
    docs=[]

    pdf_files=list(data_path.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files: {[str(file) for file in pdf_files]}")
    for pdf_file in pdf_files:
        print(f"Loading PDF file: {pdf_file}")
        try:
            loader=PyPDFLoader(str(pdf_file))
            loaded=loader.load()
            print(f"Loaded {len(loaded)} documents from {pdf_file}")
            docs.extend(loaded)
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    text_files=list(data_path.glob("**/*.txt"))
    print(f"Found {len(text_files)} TXT files: {[str(file) for file in text_files]}")
    for text_file in text_files:
        print(f"Loading TXT file: {text_file}")
        try:
            loader=TextLoader(str(text_file))
            loaded=loader.load()
            print(f"Loaded {len(loaded)} documents from {text_file}")
            docs.extend(loaded)
        except Exception as e:
            print(f"Error loading {text_file}: {e}")

    return docs