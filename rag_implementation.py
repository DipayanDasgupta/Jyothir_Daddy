# -*- coding: utf-8 -*-
"""
RAG_Implementation_with_Improved_Routing.py

This script implements an advanced RAG pipeline using the Gemma 2 9B model,
with improved routing and performance optimizations.
"""

# --- Core Imports ---
import os
import textwrap
import torch

# --- LangChain Imports ---
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.chains.router import MultiRouteChain
from langchain.chains.router.embedding_router import EmbeddingRouterChain

# --- Transformers Imports for the LLM ---
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- Settings ---
INPUT_DIR = "input"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_NAME = "google/gemma-2-9b-it"

# RAG & Retriever settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 5

# --- 1. Document Loading and Processing ---

def load_and_split_documents():
    """Loads documents from the INPUT_DIR and splits them into chunks."""
    docs = []
    print(f"Loading documents from '{INPUT_DIR}'...")
    if not os.path.exists(INPUT_DIR) or not os.listdir(INPUT_DIR):
        print(f"Error: Input directory '{INPUT_DIR}' is empty or not found. Please add your documents.")
        return None

    for fname in os.listdir(INPUT_DIR):
        fpath = os.path.join(INPUT_DIR, fname)
        if fname.lower().endswith(".pdf"):
            loader = PyPDFLoader(fpath)
            docs.extend(loader.load())

    if not docs:
        print("No PDF documents were loaded. Exiting.")
        return None

    print(f"Loaded {len(docs)} raw PDF pages.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks (size≈{CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks

# --- 2. Setup Embeddings, Vector Store, and LLM ---

def setup_components():
    """Initializes embeddings, vector store, retriever, and the Gemma 2 LLM."""
    chunks = load_and_split_documents()
    if not chunks:
        return None, None, None

    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        model_kwargs={'device': device}
    )

    print("Building FAISS index for document retrieval...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )
    print("FAISS index built.")

    # --- Gemma 2 9B Model Setup with Quantization ---
    print(f"Loading LLM: {LLM_NAME}...")

    # Configure 4-bit quantization to save memory
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME,
        device_map="auto", # Automatically distributes model across GPUs/CPU
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16
    )

    # Create the HuggingFace pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.3,
        top_p=0.95,
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("Gemma 2 LLM pipeline ready.")

    return retriever, embeddings, llm

# --- 3. Define the Router and Destination Chains ---

def setup_router_chain(retriever, embeddings, llm):
    """Sets up the main router chain to direct queries."""
    
    # RAG Chain - Using a chat-style prompt for better instruction following
    rag_prompt_template = """<start_of_turn>user
You are a specialized assistant for the Shaastra 2025 tech fest.
Answer the user's question based *only* on the following context.
If the answer is not found in the context, say "I cannot find information about that in the provided documents." Do not make up an answer.
Keep your answers concise and directly related to the question.

CONTEXT:
{context}

QUESTION:
{question}<end_of_turn>
<start_of_turn>model
"""
    QA_PROMPT = PromptTemplate(template=rag_prompt_template, input_variables=["context", "question"])

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True
    )

    # General Chain - For conversational or out-of-scope questions
    general_prompt_template = """<start_of_turn>user
You are a helpful and friendly assistant. Answer the following question.

QUESTION:
{query}<end_of_turn>
<start_of_turn>model
"""
    GENERAL_PROMPT = PromptTemplate(template=general_prompt_template, input_variables=["query"])
    general_chain = LLMChain(llm=llm, prompt=GENERAL_PROMPT)

    # Improved Route Descriptions for better routing
    route_descriptions = [
        {
            "name": "knowledge_base_qa",
            "description": "Good for answering specific questions about Shaastra 2025 events, schedules, venues, timings, lectures, or workshops like 'CP Potpourri' or 'Robowars'."
        },
        {
            "name": "general_qa",
            "description": "Use this for conversational greetings, general knowledge questions, or topics unrelated to the Shaastra tech fest."
        }
    ]

    # Re-structure for the from_prompts method
    router_prompts = [rd["description"] for rd in route_descriptions]
    router_destinations = [rd["name"] for rd in route_descriptions]

    router_chain = EmbeddingRouterChain.from_prompts(
        prompt_infos=list(zip(router_destinations, router_prompts)),
        embeddings=embeddings,
        # We can still use FAISS here, it's a valid VectorStore for the router
        vectorstore_cls=FAISS
    )

    destination_chains = {
        "knowledge_base_qa": rag_chain,
        "general_qa": general_chain,
    }

    # Setup the MultiRouteChain
    full_router_chain = MultiRouteChain(
        router_chain=router_chain,
        destination_chains=destination_chains,
        default_chain=general_chain, # Fallback if routing fails
        verbose=True
    )

    print("Router chain setup complete.")
    return full_router_chain