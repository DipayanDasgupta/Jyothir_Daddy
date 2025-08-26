# -*- coding: utf-8 -*-
"""
RAG_Implementation_with_Improved_Routing.py

This script implements a Retrieval-Augmented Generation (RAG) pipeline
with an advanced router to intelligently handle different types of queries.
"""

# --- Core Imports ---
import os
import textwrap
from typing import List

# --- LangChain Imports ---
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS, Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.chains.router import MultiRouteChain
from langchain.chains.router.embedding_router import EmbeddingRouterChain
from langchain_core.documents import Document

# --- Transformers Imports for the LLM ---
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# --- Settings ---
INPUT_DIR = "input"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_NAME = "google/flan-t5-base"

# RAG & Retriever settings
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
TOP_K = 4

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
        low = fname.lower()
        if low.endswith(".pdf"):
            loader = PyPDFLoader(fpath)
            docs.extend(loader.load())
        elif low.endswith(".txt") or low.endswith(".md"):
            loader = TextLoader(fpath, encoding="utf-8")
            docs.extend(loader.load())
    
    if not docs:
        print("No documents were loaded. Exiting.")
        return None
        
    print(f"Loaded {len(docs)} raw docs/pages.")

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
    """Initializes embeddings, vector store, retriever, and the LLM."""
    chunks = load_and_split_documents()
    if not chunks:
        return None, None, None

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)

    print("Building FAISS index for document retrieval...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": 20, "lambda_mult": 0.5}
    )
    print("FAISS index built.")

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_NAME)
    gen_pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_new_tokens=256,
        do_sample=False,
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)
    print("LLM pipeline ready.")
    
    return retriever, embeddings, llm

# --- 3. Define the Router and Destination Chains ---

def setup_router_chain(retriever, embeddings, llm):
    """Sets up the main router chain to direct queries."""
    # RAG chain setup
    rag_prompt_template = """You are a helpful assistant that only answers from the provided context.
If the answer is not contained in the context, reply exactly with "I don't know".
Keep the answer concise.

Context:
{context}

Question: {question}
Answer:"""
    QA_PROMPT = PromptTemplate(template=rag_prompt_template, input_variables=["context", "question"])
    
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True
    )

    # General chain setup
    general_prompt_template = """You are a helpful assistant. Answer the following question.

Question: {query}
Answer:"""
    GENERAL_PROMPT = PromptTemplate(template=general_prompt_template, input_variables=["query"])
    
    # Fix: Wrap the RunnableSequence in a legacy LLMChain for compatibility with MultiRouteChain
    general_chain = LLMChain(llm=llm, prompt=GENERAL_PROMPT)

    # Route descriptions
    route_descriptions = [
        ("knowledge_base_qa", "Good for answering questions about specific documents, events, departments, and entities like CLT or CP Potpourri"),
        ("general_qa", "Good for answering general knowledge questions about the world, such as history, science, geography, or famous people"),
    ]
    
    # Setup the router chain
    router_chain = EmbeddingRouterChain.from_names_and_descriptions(
        names_and_descriptions=route_descriptions,
        vectorstore_cls=Chroma,
        embeddings=embeddings
    )

    # Map the router's output to the actual chain
    destination_chains = {
        "knowledge_base_qa": rag_chain,
        "general_qa": general_chain,
    }

    # Setup the MultiRouteChain
    full_router_chain = MultiRouteChain(
        router_chain=router_chain,
        destination_chains=destination_chains,
        default_chain=general_chain,
        verbose=True
    )

    print("Router chain setup complete.")
    return full_router_chain

# --- 4. Main Execution Block ---

def pretty_print_response(response):
    """Formats and prints the final response."""
    print("-" * 80)
    print("Final Answer:")
    
    answer_text = response.get("result", "No result found.")
    print(textwrap.fill(answer_text, width=80))

    if isinstance(response.get("result"), dict) and "source_documents" in response["result"]:
        source_docs = response["result"]["source_documents"]
        print("-" * 80)
        print("Sources:")
        for i, doc in enumerate(source_docs):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            content_preview = textwrap.shorten(doc.page_content.strip(), width=100, placeholder="...")
            print(f"  [{i+1}] Source: {source}, Page: {page}")
            print(f"      Content: '{content_preview}'")
    print("-" * 80)

if __name__ == "__main__":
    retriever, embeddings, llm = setup_components()

    if retriever and embeddings and llm:
        router = setup_router_chain(retriever, embeddings, llm)
        
        print("\nEnter your query. Type 'exit' to quit.")
        while True:
            query = input("Q: ")
            if query.lower() == 'exit':
                break
            
            response = router.invoke({"query": query})
            pretty_print_response(response)