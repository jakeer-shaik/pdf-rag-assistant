import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path


def process_all_padfs(path_dir):
    """Processing all the pdf files from the path_dir"""
    all_documents = []
    pdf_dir = Path(path_dir)
    
    #getting the list of all the pdf files from this directory from sub fiolders also
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    
    print(f"Found {len(pdf_files)} PDF files to process")
    
    for pdf_file in pdf_files:
        print(f"\n Processing: {pdf_file.name}")
        try:
            file_loader = PyPDFLoader(str(pdf_file))
            # Loads  all the pages as Document object
            document = file_loader.load()
            for doc in document:
                doc.metadata['sourse_file']=pdf_file.name
                doc.metadata['file_type']='pdf'
            
            all_documents.extend(document)
            print(f"Loaded {len(document)} pages")
        except Exception as e:
            print(f"Error: {e}")
    print(f"\n Local Documents Loaded: {len(all_documents)}")
    return all_documents

# all_pdf_documents = process_all_padfs("../data")

# print(all_pdf_documents)

"""Making the chuncks"""

def split_document(document,chunk_size=1000,chunk_overlap=200):
    """Splitting the document into the smaller chunks for the better Rag performance"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""]
    )
    split_doc = text_splitter.split_documents(document)
    print(f"Split {len(document)} documents into {len(split_doc)} chunks")
    
    # if split_doc:
    #     print(f"\Example Chunks: ")
    #     print(f"\n Content: {split_doc[0].page_content}")
    #     print(f"\n Metadata: {split_doc[0].metadata}")
        
    return split_doc

# chunks = split_document(all_pdf_documents)
# print("The Chunks are :", chunks)


if __name__ == "__main__":
    all_pdf_documents = process_all_padfs("../data")
    chunks = split_document(all_pdf_documents)
    