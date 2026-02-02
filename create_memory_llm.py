from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

Data_path="Data/"
def loader_pdf(data):
    loader=DirectoryLoader(data,glob="*.pdf",loader_cls=PyPDFLoader)
    
    document=loader.load()
    return document
documnets=loader_pdf(data=Data_path)
# print(len(documnets))

def split_text(extract_data):
    text_split=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    text_chunk=text_split.split_documents(extract_data)
    return text_chunk

text_chunks=split_text(extract_data=documnets)
#print(len(text_chunks))


def get_embedding():
    embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
    return embedding
embedding=get_embedding()

store="vector/db_faiss"
vectore=FAISS.from_documents(text_chunks,embedding)
vectore.save_local(store)