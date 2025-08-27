import streamlit as st
import os
from rag_implementation import setup_components, setup_router_chain

# Use Streamlit's caching to load the model and components only once.
@st.cache_resource(show_spinner="Loading Gemma-2 RAG Pipeline...")
def load_chain():
    """Load and cache the router chain to avoid reloading on every interaction."""
    retriever, embeddings, llm = setup_components()
    if not all([retriever, embeddings, llm]):
        st.error("Failed to initialize components. Please check the 'input' folder, dependencies, and Hugging Face authentication.")
        return None
    return setup_router_chain(retriever, embeddings, llm)

# ---- UI Configuration ----
st.set_page_config(page_title="Shaastra 2025 Chatbot", layout="wide")
st.title("🤖 Shaastra 2025 Chatbot (Powered by Gemma 2)")
st.write("Ask me about the Shaastra 2025 schedule, or ask a general knowledge question. I'll route your query to the right place.")

# Load the main chain
router_chain = load_chain()

if router_chain:
    # ---- Chat History Management ----
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Hi! How can I help you with Shaastra 2025 today?"}]

    # Display prior chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ---- User Input and Response Generation ----
    if prompt := st.chat_input("Ask about an event, like 'When is Robowars?'"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking with Gemma 2..."):
                # Use 'query' for MultiRouteChain's input key
                response = router_chain.invoke({"query": prompt})
                
                # --- Robust Response Parsing ---
                answer_text = "Sorry, I encountered an issue finding an answer."
                source_docs = []

                # The output from MultiRouteChain is in the 'result' key
                chain_output = response.get('result', {})

                if isinstance(chain_output, dict):
                    # RAG chain output
                    if 'source_documents' in chain_output:
                        answer_text = chain_output.get('result', answer_text).strip()
                        source_docs = chain_output.get('source_documents', [])
                    # General LLMChain output
                    elif 'text' in chain_output:
                        answer_text = chain_output.get('text').strip()
                # Fallback for simple string output
                elif isinstance(chain_output, str):
                    answer_text = chain_output.strip()

                # Get the route taken for transparency
                route_name = response.get('destination', 'unknown').replace('_', ' ').title()

                # --- Format and display the final response ---
                full_response = f"{answer_text}\n\n"
                full_response += f"***Route Taken:*** `{route_name}`"

                if source_docs:
                    full_response += "\n\n***Sources:***\n"
                    for i, doc in enumerate(source_docs):
                        source = os.path.basename(doc.metadata.get("source", "Unknown"))
                        page = doc.metadata.get("page", "N/A")
                        full_response += f"- **{i+1}:** *{source}* (Page: {page})\n"

                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
else:
    st.warning("The RAG pipeline could not be loaded. Please check the console for specific errors.")