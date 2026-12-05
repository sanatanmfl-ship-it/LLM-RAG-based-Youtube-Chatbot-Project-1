
# ==========================================
# STAGE 2: RETRIEVAL
# ==========================================


from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# Step 2 Initialize Embeddings
# ==========================================

embedding=OllamaEmbeddings(
    model="nomic-embed-text"
)


# ==========================================
# Step 3 Load FAISS Vector store
# ==========================================

Vector_store_index="Vector_Store_embeddings"

vector_store=FAISS.load_local(
    Vector_store_index,
    embeddings=embedding,
    allow_dangerous_deserialization=True
)

print("Vector Store Loaded")


# ==========================================
# Step 4: User Query
# ==========================================

query=input("\n Enter the query: ").strip()


# ==========================================
# Step 5: Vectorstore  similarity score results
# ==========================================

result_1_similarity_score=vector_store.similarity_search_with_score(query,k=3)

for i,(document,score) in enumerate(result_1_similarity_score):    ## Tuple Unpacking bcoz it returns tuples

    print(f"\n Document page is :{i+1}")
    
    print(f"\n The Document content is:\n {document.page_content}")
    
    print(f"\n The Metadata is:\n {document.metadata}")
    
    
    print(f"\n The Document score is:\n {score}")
    

# ==========================================
# Step 6 : MMR Retriver
# ==========================================

mmr_retriever=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":5,
        "lambda_mult":0.5 ## 0.5 for balance between diversity and relevance
    }
)
## lambda_mult - 1.0 = High Relevance
## lambda_mult - 0 = High Diversity

retrieved_docs=mmr_retriever.invoke(query)

for i,document in enumerate(retrieved_docs):   ## It returns lists

    print(f"\n Document page is :{i+1}")
    
    print("\nThe Page Contents are :")

    print(f"\n The Document content is:\n {document.page_content}")
    
    print("\nThe Meta Data is :")

    print(f"\n The Metadata is:\n {document.metadata}")
    
    
print("\nRetrieval Completed Successfully!")
