import streamlit as st
import os
from rag_backend import extract_and_chunk_pdf, create_vector_db, create_knowledge_graph, hybrid_query_stream_engine

# --- Page Configuration ---
st.set_page_config(
    page_title="Hybrid RAG Nexus",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Posh Styling via Markdown Injection
st.markdown("""
    <style>
    .main { background-color: #0f1116; color: #ffffff; }
    .stHeading h1 { color: #00ffcc !important; font-family: 'Helvetica Neue', sans-serif; font-weight: 800; }
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #00ffcc 0%, #0099ff 100%);
        color: black; font-weight: bold; border: none; border-radius: 8px;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.03);
        box-shadow: 0px 0px 15px rgba(0, 255, 204, 0.6);
    }
    .metric-box {
        background-color: #1a1c23;
        padding: 10px;
        border-radius: 6px;
        border-left: 4px solid #00ffcc;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🕸️ Hybrid RAG Knowledge Nexus")
st.caption("⚡ Powered by FAISS (Vector DB) + NetworkX (Knowledge Graph) + OpenAI Streaming & Memory")
st.write("---")

# --- Session State Initialization ---
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "knowledge_graph" not in st.session_state:
    st.session_state.knowledge_graph = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("📂 Document Control Center")
    uploaded_file = st.file_uploader("Upload architecture/spec PDF", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("🚀 Ingest & Build Dual-Routes"):
            temp_file_path = os.path.join(".", uploaded_file.name)
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            with st.spinner("Processing document pipelines simultaneously..."):
                try:
                    chunks = extract_and_chunk_pdf(temp_file_path)
                    
                    st.info("🧬 Route A: Feeding Text Chunks into FAISS Vector DB...")
                    st.session_state.vector_db = create_vector_db(chunks)
                    
                    st.info("🕸️ Route B: Extracting Entities into NetworkX Knowledge Graph...")
                    st.session_state.knowledge_graph = create_knowledge_graph(chunks)
                    
                    st.success("✅ Dual-Route Ingestion Matrix Complete!")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                finally:
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                        
    if st.session_state.chat_history:
        st.write("---")
        if st.sidebar.button("🗑️ Clear Active Memory"):
            st.session_state.chat_history = []
            st.rerun()

# --- Main Interface Chat Frame ---
if st.session_state.vector_db is None or st.session_state.knowledge_graph is None:
    st.warning("👈 Please upload your PDF architecture blueprint and trigger the Ingestion Engine in the sidebar to begin.")
else:
    st.subheader("💬 Query the Hybrid Engine")
    
    # Display Chat Messages & Historical Metadata
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "stats" in message:
                stats = message["stats"]
                with st.expander("🔍 View Retrieval Inspection Details"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"<div class='metric-box'>📚 <b>Vector Chunks Searched:</b> {stats['chunk_count']}</div>", unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"<div class='metric-box'>🕸️ <b>Graph Connections Matched:</b> {stats['graph_count']}</div>", unsafe_allow_html=True)
                    
                    inspect_tabs = st.tabs(["📄 Raw Text Chunks Used", "🔗 Graph Relations Found"])
                    with inspect_tabs[0]:
                        for idx, chunk in enumerate(stats["raw_chunks"]):
                            st.caption(f"Chunk #{idx+1}:")
                            st.code(chunk, language="text")
                    with inspect_tabs[1]:
                        if stats["raw_relations"]:
                            for rel in stats["raw_relations"]:
                                st.markdown(f"`{rel}`")
                        else:
                            st.write("No explicit nodes matched query keywords.")
            
    # Handle user query input
    if user_query := st.chat_input("Ask something about the application infrastructure..."):
        with st.chat_message("user"):
            st.markdown(user_query)
            
        # Create an empty container dictionary to safely grab meta statistics from generator scope
        meta_payload = {}
        
        # Trigger the streaming configuration
        stream_generator = hybrid_query_stream_engine(
            user_query, 
            st.session_state.vector_db, 
            st.session_state.knowledge_graph,
            st.session_state.chat_history,
            meta_payload
        )
        
        # Stream the assistant text out live on screen
        with st.chat_message("assistant"):
            st.write_stream(stream_generator)
            
            # Render the Retrieval Telemetry safely below the stream block
            with st.expander("🔍 View Retrieval Inspection Details", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"<div class='metric-box'>📚 <b>Vector Chunks Searched:</b> {meta_payload.get('chunk_count', 0)}</div>", unsafe_allow_html=True)
                with col2:
                    st.markdown(f"<div class='metric-box'>🕸️ <b>Graph Connections Matched:</b> {meta_payload.get('graph_count', 0)}</div>", unsafe_allow_html=True)
                
                inspect_tabs = st.tabs(["📄 Raw Text Chunks Used", "🔗 Graph Relations Found"])
                with inspect_tabs[0]:
                    for idx, chunk in enumerate(meta_payload.get("raw_chunks", [])):
                        st.caption(f"Chunk #{idx+1}:")
                        st.code(chunk, language="text")
                with inspect_tabs[1]:
                    relations = meta_payload.get("raw_relations", [])
                    if relations:
                        for rel in relations:
                            st.markdown(f"`{rel}`")
                    else:
                        st.write("No explicit nodes matched query keywords.")
                            
        # Commit this prompt and answer to session history state
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        st.session_state.chat_history.append({
            "role": "assistant", 
            "content": meta_payload.get("full_answer", ""),
            "stats": {
                "chunk_count": meta_payload.get("chunk_count", 0),
                "raw_chunks": meta_payload.get("raw_chunks", []),
                "graph_count": meta_payload.get("graph_count", 0),
                "raw_relations": meta_payload.get("raw_relations", [])
            }
        })