# app.py
import streamlit as st
from rag_implementation import setup_components, setup_router_chain
import textwrap

# Use Streamlit's caching to load the model and components only once.
@st.cache_resource(show_spinner="Loading RAG pipeline...")
def load_chain():
    """Load and cache the router chain to avoid reloading on every interaction."""
    retriever, embeddings, llm = setup_components()
    if not all([retriever, embeddings, llm]):
        st.error("Failed to initialize components. Please check your 'input' folder and dependencies.")
        return None
    return setup_router_chain(retriever, embeddings, llm)

# ---- UI Configuration ----
st.set_page_config(page_title="Document QA with Routing", layout="wide")
st.title("📄 Document QA with Smart Routing")
st.write("Ask a question about your documents, or a general knowledge question. The system will route it appropriately.")

# Load the main chain
router_chain = load_chain()

if router_chain:
    # ---- Chat History Management ----
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display prior chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ---- User Input and Response Generation ----
    if prompt := st.chat_input("Ask your question here..."):
        # Add user message to history and display it
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Invoke the router chain with the user's query
                response = router_chain.invoke({"query": prompt})
                
                # Format the final response for display
                if isinstance(response.get("result"), dict):
                    # RAG chain: result is a dict with 'result' and 'source_documents'
                    answer_text = response["result"].get("result", "Sorry, I couldn't find an answer.")
                    source_docs = response["result"].get("source_documents", [])
                else:
                    # General chain: result is a string (from LLMChain)
                    answer_text = response.get("result", "Sorry, I couldn't find an answer.")
                    source_docs = []

                # Start with the main answer
                full_response = f"{answer_text}\n\n"

                # Add metadata about the routing decision
                route = response.get('destination', 'unknown').replace('_', ' ').title()
                full_response += f"***Route Taken:*** `{route}`\n\n"

                # Add source documents if the RAG chain was used
                if source_docs:
                    full_response += "***Sources:***\n"
                    for i, doc in enumerate(source_docs):
                        source = doc.metadata.get("source", "Unknown").split('/')[-1]
                        page = doc.metadata.get("page", "N/A")
                        full_response += f"- **{i+1}:** *{source}* (Page: {page})\n"

                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
else:
    st.warning("Please add documents to the 'input' folder and restart the app.")