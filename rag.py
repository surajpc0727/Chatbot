# from uuid import uuid4
# from pathlib import Path
# import os

# from dotenv import load_dotenv
# from huggingface_hub import login 


# from langchain_community.document_loaders import (
#     PyPDFLoader,
#     Docx2txtLoader,
#     TextLoader
# )

# from langchain_text_splitters import RecursiveCharacterTextSplitter

# #Vector Database
# from langchain_chroma import Chroma

# #LLM
# from langchain_groq import ChatGroq

# #Embeddings
# from langchain_huggingface import HuggingFaceEmbeddings

# #Modern Retrival Chain
# from langchain_classic.chains.retrieval import create_retrieval_chain
# from langchain_classic.chains.combine_documents import (
#     create_stuff_documents_chain
# )
# from langchain_core.prompts import ChatPromptTemplate


# #Load Envirnment Variables
# load_dotenv()


# #Configuration
# CHUNK_SIZE=1000
# EMBEDDING_MODEL="Alibaba-NLP/gte-base-en-v1.5"

# VECTOR_STORE_DIR= Path(__file__).parent /"resources/vector_store"

# COLLECTION_NAME= "real_estate"

# hf_token= os.getenv("HUGGINGFACEHUB_API_TOKEN")


# #Hugging Face authentication (optional for public models)
# if hf_token:
#     login(token=hf_token)
    
# # Global Component
# llm=None
# vector_store=None


# #Initialize LLM and vector Databse
# def initialize_component():
    
#     global llm,vector_store
    
#     if llm is None:
#         llm=ChatGroq(
#             model="qwen/qwen3.8-27b",
#             temperature=0.9,
#             max_tokens=500
#         )
    
#     if vector_store is None:
        
#         ef=HuggingFaceEmbeddings(
#             model_name=EMBEDDING_MODEL,
#             model_kwargs={"trust_remote_code":True}
#         )
        
#         VECTOR_STORE_DIR.mkdir(parents=True,exist_ok=True)
        
#         vector_store=Chroma(
#             collection_name=COLLECTION_NAME,
#             embedding_function=ef,
#             persist_directory=str(VECTOR_STORE_DIR)
#         )
        
        
# # Process Uplaoded Documents
# def process_documents():
#     """
#     Loads PDF,DOCX and TXT files,
#     splits them into chunks and stores them in ChromaDB.
#     """
    
#     yield "Initializing Components....🟩"
    
#     initialize_component()
    
#     # Reset Existing Collection
#     vector_store.reset_collection()
    
#     yield "Resetting Vector Store....🟩"
    
#     # Load Documents
#     data=[]
    
#     for file_path in file_paths:
#         file_path=Path(file_path)
#         ext=file_path.suffix.lower()
        
#         if ext == ".pdf":
#             loader=PyPDFLoader(str(file_path))
            
#         elif ext == ".docx":
#             loader= Docx2txtLoader(str(file_path))
                    
#         elif ext == ".txt":
#             loader=TextLoader(
#                 str(file_path),
#                 encoding="utf-8"
#             )
            
#         else:
#             yield f"⚠️ Skipping unsupported file type: {file_path.name}"
#             continue
        
#         data.extend(loader.load())
        
#     if not data:
#         yield "No Supported documents found....❌"
#         return
    
#     yield "Splitting text into chunks....🟩"
    
#     # Split Documents
#     text_splitter=RecursiveCharacterTextSplitter(
#         separators=["\n\n","\n","."," "],
#         chunk_size=CHUNK_SIZE,
#         chunk_overlap=150
#     )
    
#     docs=text_splitter.split_documents(data)
    
#     if not docs:
#         yield "No text chunks generated....❌"
#         return
    
#     yield "Adding Chunks to vector database.....🟩"
    
#     # Generate unique IDs
#     uuids=[str(uuid4()) for _ in range(len(docs))]
    
#     # Store Document in ChromaDB
#     vector_store.add_documents(
#         docs,
#         ids=uuids
#     )
    
#     yield "Done Adding documents to vectore DB.....🟩"
    
    
# # Generate answers using RAG
# def generate_answer(query):
#     """
#     Retreves relevant document chunks and
#     generate an answer using the groq LLM
#     """

#     global llm, vector_store

#     if vector_store is None or llm is None:
#         initialize_component()

#     #Define prompt
#     prompt=ChatPromptTemplate.from_messages([
#         (
#             "system",
#             """
#             You are a helful realstate assistant.
            
#             Answet the question using only the information 
#             provide in the context
            
#             if the answer is not avilable in context
#             clearly state that you dont know
            
#             Do not makeup information
            
#             Context
#             {context}
#             """
#         ),
#         ("Human","{input}")
#     ])

#     #Create doc combinarion chain
#     document_chain = create_stuff_documents_chain(
#         vector_store.as_retriever(
#             search_kwargs={"k":4}
#         ),
#         document_chain

#     )

#     # Execure RAG pipeline   
#     result=retrieval_chain.invoke({
#         "input": query
#     })

#     # Extract answer
#     answer= result["answer"]

#     # Extract sources documents
#     sources= list(set(
#         doc.metadata.get("source", "Unknown")
#         for doc in result.get("context",[])
#     ))

#     return answer, sources


from uuid import uuid4
from pathlib import Path
import os

from dotenv import load_dotenv
from huggingface_hub import login

# Document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)

# Text splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector database
from langchain_chroma import Chroma

# LLM
from langchain_groq import ChatGroq

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Modern retrieval chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()


# Configuration
CHUNK_SIZE = 1000
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"

VECTOR_STORE_DIR = Path(__file__).parent / "resources/vector_store"

COLLECTION_NAME = "real_estate"

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")


# Hugging Face authentication (optional for public models)
if hf_token:
    login(token=hf_token)


# Global components
llm = None
vector_store = None


# Initialize LLM and Vector Database
def initialize_components():

    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
            model="qwen/qwen3.8-27b",
            temperature=0.9,
            max_tokens=500
        )

    if vector_store is None:

        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True}
        )

        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTOR_STORE_DIR)
        )


# Process uploaded documents
def process_documents(file_paths):
    """
    Loads PDF, DOCX and TXT files,
    splits them into chunks and stores them in ChromaDB.
    """

    yield "Initializing components...✅"

    initialize_components()

    # Reset existing collection
    vector_store.reset_collection()

    yield "Resetting vector store...✅"

    # Load documents
    data = []

    for file_path in file_paths:

        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))

        elif ext == ".docx":
            loader = Docx2txtLoader(str(file_path))

        elif ext == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

        else:
            yield f"⚠️ Skipping unsupported file type: {file_path.name}"
            continue

        data.extend(loader.load())

    if not data:
        yield "No supported documents found.❌"
        return

    yield "Splitting text into chunks...✅"

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=150
    )

    docs = text_splitter.split_documents(data)

    if not docs:
        yield "No text chunks generated.❌"
        return

    yield "Adding chunks to vector database...✅"

    # Generate unique IDs
    uuids = [str(uuid4()) for _ in range(len(docs))]

    # Store documents in ChromaDB
    vector_store.add_documents(
        docs,
        ids=uuids
    )

    yield "Done adding docs to vector database...✅"


# Generate answers using RAG
def generate_answer(query):
    """
    Retrieves relevant document chunks and
    generates an answer using the Groq LLM.
    """

    global llm, vector_store

    if vector_store is None or llm is None:
        initialize_components()

    # Define prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful real estate assistant.

            Answer the question using only the
            information provided in the context.

            If the answer is not available in the
            context, clearly state that you don't know.

            Do not make up information.

            Context:
            {context}
            """
        ),
        ("human", "{input}")
    ])

    # Create document combination chain
    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    # Create retrieval chain
    retrieval_chain = create_retrieval_chain(
        vector_store.as_retriever(
            search_kwargs={"k": 4}
        ),
        document_chain
    )

    # Execute RAG pipeline
    result = retrieval_chain.invoke({
        "input": query
    })

    # Extract answer
    answer = result["answer"]

    # Extract source documents
    sources = list(set(
        doc.metadata.get("source", "Unknown")
        for doc in result.get("context", [])
    ))

    return answer, sources
