# ==========================================
# STAGE 4: GENERATION
# ==========================================

## Step 1: Importing Required Libraries

from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI

from langchain_core.runnables import RunnableSequence,RunnableParallel
from augmentation import parallel_chain,rag_prompt
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# Step 2 : Model Provider
# ==========================================
load_dotenv()

MODEL_Provider=input("\n Enter the model name(ollama,gemini,mistral,groq): ").strip()

if MODEL_Provider=="ollama":
    model_1=ChatOllama(
        model="qwen2.5:3b",
        temperature=0.1
    )

elif MODEL_Provider=="gemini":
    model_1=ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.1
    )
    
elif MODEL_Provider=="groq":
    model_1=ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1
    )

elif MODEL_Provider=="mistral":
    model_1=ChatMistralAI(
        model="ministral-3b-2512",
        temperature=0.1
    )


    
# ==========================================
# Step 3: Creating the Output Parser
# ==========================================
parser=StrOutputParser()
# ==========================================
# Step 4: Creating main chain
# ==========================================

main_chain=RunnableSequence(
    parallel_chain,
    rag_prompt,
    model_1,
    parser
)
"""
# ==========================================
# Step 5: Testing the Generation Chain(Optional)
# ==========================================

query=input("\n Enter the query: ").strip()

response=main_chain.invoke(query)

print("=" * 50)
print("FINAL CHATBOT RESPONSE")
print("=" * 50)

print(response)
"""