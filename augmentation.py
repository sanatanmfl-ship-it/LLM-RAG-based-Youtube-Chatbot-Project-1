# ==========================================
# STAGE 3: Augmentation
# ==========================================

## 1. Importing Required Libraries

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (RunnableSequence,RunnableParallel,RunnableLambda,RunnablePassthrough)
## Testing Augmentation Importing Retriever
from retrieval import mmr_retriever

# ==========================================
# Step 2: Creating a function for Augmentation
# ==========================================

def format_docs(retrieved_docs):
    full_context="\n".join(
        document.page_content for document in retrieved_docs
    )
    
    return full_context

# ==========================================
# Step 3 : Creating the context chain
# ==========================================

context_chain=RunnableSequence(
    mmr_retriever,
    RunnableLambda(format_docs)
)

# ==========================================
# Step 4: Creating parallel_chain
# ==========================================
parallel_chain=RunnableParallel({
    "full_content":context_chain,
    "query":RunnablePassthrough()
    
})

# ==========================================
# Step 5: Creating RAG prmpt
# ==========================================

rag_prompt=ChatPromptTemplate.from_template(
    template="""
    You are Youtube Video Chatbot excellent assistant,
    which analyzes Video Transcript and answers based on the 
    context given below. If you dont get answers from the video,
    then say ,I dont know the response, do not hallucinate.
    
    Context:
    {full_content}
    
    Query:
    {query}
    
    
    """
    
)

"""
# ==========================================
# Step 6: Test Augmented Prompt (Invoking Parallel and Rag prompt)  (***Optional***)
# ==========================================

query=input("\n Enter the question: ").strip()

parallel_chain_response=parallel_chain.invoke(query)

print("="*50)
print("The Parallel Chain Response")
print("="*50)

print(f"\n The Parallel chain response :\n {parallel_chain_response}")

## Do not invoke query in rag_prompt since , it is already invoked in parallel chain 
## just invoke parallel chain output in rag-prompt i.e. prompt_value
prompt_value=rag_prompt.invoke(parallel_chain_response)

 ## To string function called, so contents are printed line by line

print("="*50)
print("The Augmented Response")
print("="*50)

print(f"\n The Augmented response :\n {prompt_value.to_string()}")
"""