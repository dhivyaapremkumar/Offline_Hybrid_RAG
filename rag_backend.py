import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import networkx as nx
from openai import OpenAI

# Load environment variables
load_dotenv()

def extract_and_chunk_pdf(file_path):
    """Reads a PDF file and splits it into smaller text chunks."""
    reader = PdfReader(file_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    return text_splitter.split_text(full_text)


# --- ROUTE A: VECTOR DATABASE STORAGE ---
def create_vector_db(chunks):
    """Converts text chunks into embeddings and indexes them in a local FAISS database."""
    embeddings = OpenAIEmbeddings()
    vector_db = FAISS.from_texts(chunks, embeddings)
    return vector_db


# --- ROUTE B: KNOWLEDGE GRAPH STORAGE ---
def create_knowledge_graph(chunks):
    """Extracts entity relationships from chunks using an LLM and indexes them in NetworkX."""
    G = nx.Graph()
    client = OpenAI()
    
    # Processing the first 15 chunks for stable performance
    sample_chunks = chunks[:15] 
    
    for chunk in sample_chunks:
        prompt = f"""
        Extract up to 3 key structural relationships from this text.
        Format your response strictly as lines of text like this:
        Entity1 | relationship | Entity2

        Text: {chunk}
        """
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a precise data engineer. Output only the requested format, nothing else."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            lines = response.choices[0].message.content.strip().split("\n")
            for line in lines:
                if "|" in line:
                    parts = line.split("|")
                    if len(parts) == 3:
                        G.add_edge(parts[0].strip(), parts[2].strip(), relation=parts[1].strip())
        except Exception:
            continue
            
    return G


# --- HYBRID RETRIEVAL & STREAMING RESPONSE ENGINE ---
def hybrid_query_stream_engine(query, vector_db, knowledge_graph, chat_history_list, meta_container):
    """
    Simultaneously pulls context from Vector DB and Knowledge Graph,
    assembles history, and streams response text chunks.
    Populates 'meta_container' dictionary directly with stats to avoid write_stream errors.
    """
    # 1. Retrieve from Route A (Vector DB Semantic Search)
    vector_results = vector_db.similarity_search(query, k=3)
    retrieved_chunks = [doc.page_content for doc in vector_results]
    vector_context = "\n".join(retrieved_chunks)
    
    # 2. Retrieve from Route B (Knowledge Graph Structural Search)
    graph_context_list = []
    retrieved_relations = []
    query_words = query.lower().split()
    
    for u, v, data in knowledge_graph.edges(data=True):
        if any(word in u.lower() or word in v.lower() for word in query_words):
            relationship_string = f"{u} ➔ ({data['relation']}) ➔ {v}"
            retrieved_relations.append(relationship_string)
            graph_context_list.append(f"- {u} is connected to {v} via '{data['relation']}'")
            
    graph_context = "\n".join(graph_context_list[:10])
    
    # Populate metadata back to frontend container right away
    meta_container["chunk_count"] = len(retrieved_chunks)
    meta_container["raw_chunks"] = retrieved_chunks
    meta_container["graph_count"] = len(retrieved_relations)
    meta_container["raw_relations"] = retrieved_relations
    
    # 3. Combine the retrieved intelligence
    combined_context = f"""
    --- SEMANTIC CONTENT CONTEXT (From Vector Database) ---
    {vector_context}

    --- STRUCTURAL RELATIONSHIPS CONTEXT (From Knowledge Graph) ---
    {graph_context if graph_context else "No direct structural relationships mapped for this keyword."}
    """
    
    # 4. Construct Full Conversation Messages (Memory + Context)
    messages = [
        {"role": "system", "content": "You are an advanced hybrid RAG AI. Synthesize the provided Vector database context, Knowledge Graph facts, and session history to give an accurate response."}
    ]
    
    # Add older chat history messages from session memory
    for msg in chat_history_list:
        messages.append({"role": msg["role"], "content": msg["content"]})
        
    # Append the newest user question wrapped in the fresh hybrid context
    user_prompt = f"Context Information:\n{combined_context}\n\nQuestion: {query}"
    messages.append({"role": "user", "content": user_prompt})
    
    # 5. Generate Response via Streaming Protocol
    client = OpenAI()
    try:
        response_stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
            stream=True
        )
        
        full_answer = ""
        for chunk in response_stream:
            text_content = chunk.choices[0].delta.content
            if text_content:
                full_answer += text_content
                yield text_content # ONLY yielding strings here now!
                
        # Store full text back to metadata map for safe state commitments
        meta_container["full_answer"] = full_answer

    except Exception as e:
        yield f"⚠️ Error generating streaming response: {str(e)}"