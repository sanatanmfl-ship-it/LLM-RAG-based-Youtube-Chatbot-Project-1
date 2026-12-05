
# ==========================================
# STAGE 1: INDEXING
# ==========================================

## Import Libraries 

from langchain_ollama import OllamaEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.document_loaders import YoutubeLoader
from langchain_community.vectorstores import FAISS

# ==========================================
# 2. Load YouTube Transcript
# ==========================================

Youtube_Video_url=input("Enter the url: ").strip()

loader=YoutubeLoader.from_youtube_url(
    Youtube_Video_url,
    language=["en"]
)

documents=loader.load()

print("="*50)
print(f"The Length of Documents is :{len(documents)}")

print("="*50)

print(f"\n The Page Content is:\n {documents[0].page_content}")


print(f"\n The Meta Data is:\n {documents[0].metadata}")


# ==========================================
# 3.Initialize Embedding Model
# ==========================================

embedding=OllamaEmbeddings(
    model="nomic-embed-text"
)
# ==========================================
# 4.Creating the SemanticChunker Object
# ==========================================

text_splitter=SemanticChunker(
    embeddings=embedding,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=3
)

chunks=text_splitter.split_documents(documents)

print("="*50)
print(f"The Length of Chunks is :{len(chunks)}")

print("="*50)

print(f"\n The Page Content is:\n {chunks[0].page_content}")


print(f"\n The Meta Data is:\n {chunks[0].metadata}")


# ==========================================
# 5. Create FAISS Vector Store
# ==========================================


vector_store=FAISS.from_documents(
    embedding=embedding,
    documents=chunks
)

Vector_store_index="Vector_Store_embeddings"

vector_store.save_local(Vector_store_index)

print("\nIndexing Completed Successfully!")

print(f"FAISS Vector Embeddings Created:{Vector_store_index}")