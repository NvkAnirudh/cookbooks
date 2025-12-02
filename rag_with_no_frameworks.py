#!/usr/bin/env python
"""
INTERVIEW-READY RAG PIPELINE (30-minute format)
------------------------------------------------
Covers: Embeddings, Chunking, Retrieval, LLM Integration, Evaluation
No frameworks - Pure Python + OpenAI API
"""

import requests
import numpy as np
from typing import List, Dict, Tuple

# =============================================================================
# 1. OPENAI API CLIENT
# =============================================================================

def get_embedding(text: str, api_key: str) -> List[float]:
    """Get embedding from OpenAI API"""
    response = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"input": text, "model": "text-embedding-3-small"}
    )
    return response.json()['data'][0]['embedding']

def chat_completion(messages: List[Dict], api_key: str) -> str:
    """Get chat completion from OpenAI API"""
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": "gpt-3.5-turbo", "messages": messages, "temperature": 0.7}
    )
    return response.json()['choices'][0]['message']['content']

# =============================================================================
# 2. TEXT CHUNKING (3 Methods)
# =============================================================================

def chunk_fixed_size(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Method 1: Fixed-size chunking with overlap"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Break at word boundary
        if end < len(text):
            last_space = text.rfind(' ', start, end)
            if last_space > start:
                end = last_space
        chunks.append(text[start:end].strip())
        start = end - overlap
        if start >= len(text) - overlap:
            break
    return chunks

def chunk_semantic(text: str, api_key: str, similarity_threshold: float = 0.75, 
                   max_chunk_size: int = 500) -> List[str]:
    """Method 2: Semantic chunking based on sentence similarity"""
    # Split into sentences (simple split on '. ')
    sentences = [s.strip() + '.' for s in text.split('. ') if s.strip()]
    if not sentences:
        return []
    
    # Get embeddings for all sentences
    embeddings = [get_embedding(sent, api_key) for sent in sentences]
    
    chunks = []
    current_chunk = [sentences[0]]
    current_embedding = embeddings[0]
    
    for i in range(1, len(sentences)):
        similarity = cosine_similarity(current_embedding, embeddings[i])
        chunk_size = len(' '.join(current_chunk))
        
        # Add to current chunk if similar and under size limit
        if similarity >= similarity_threshold and chunk_size < max_chunk_size:
            current_chunk.append(sentences[i])
            # Update chunk embedding (moving average)
            current_embedding = [(a + b) / 2 for a, b in zip(current_embedding, embeddings[i])]
        else:
            # Start new chunk
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentences[i]]
            current_embedding = embeddings[i]
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def chunk_hierarchical(text: str, max_chunk_size: int = 500) -> List[str]:
    """Method 3: Hierarchical chunking (paragraphs → sentences → characters)"""
    def split_recursive(text: str, max_size: int) -> List[str]:
        if len(text) <= max_size:
            return [text] if text.strip() else []
        
        chunks = []
        
        # Try splitting by paragraphs first
        paragraphs = text.split('\n\n')
        if len(paragraphs) > 1:
            for para in paragraphs:
                chunks.extend(split_recursive(para.strip(), max_size))
            return chunks
        
        # Try splitting by sentences
        sentences = [s.strip() + '.' for s in text.split('. ') if s.strip()]
        if len(sentences) > 1:
            current = []
            current_size = 0
            for sent in sentences:
                if current_size + len(sent) > max_size and current:
                    chunks.append(' '.join(current))
                    current = [sent]
                    current_size = len(sent)
                else:
                    current.append(sent)
                    current_size += len(sent)
            if current:
                chunks.append(' '.join(current))
            return chunks
        
        # Fallback to character-level split
        mid = len(text) // 2
        last_space = text.rfind(' ', 0, mid)
        if last_space > 0:
            mid = last_space
        chunks.extend(split_recursive(text[:mid].strip(), max_size))
        chunks.extend(split_recursive(text[mid:].strip(), max_size))
        return chunks
    
    return split_recursive(text, max_chunk_size)

# =============================================================================
# 3. VECTOR OPERATIONS & RETRIEVAL
# =============================================================================

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    a_arr, b_arr = np.array(a), np.array(b)
    return np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr))

def retrieve_top_k(query_emb: List[float], doc_embs: List[List[float]], 
                   docs: List[str], k: int = 3) -> List[Tuple[str, float]]:
    """Retrieve top-k most similar documents"""
    similarities = [(doc, cosine_similarity(query_emb, emb)) 
                    for doc, emb in zip(docs, doc_embs)]
    return sorted(similarities, key=lambda x: x[1], reverse=True)[:k]

# =============================================================================
# 4. RAG PIPELINE
# =============================================================================

class SimpleRAG:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.chunks = []
        self.embeddings = []
    
    def index_documents(self, documents: List[str], chunk_size: int = 500, 
                       method: str = "fixed"):
        """
        Chunk documents and create embeddings
        
        Args:
            documents: List of documents to index
            chunk_size: Maximum chunk size
            method: Chunking method - "fixed", "semantic", or "hierarchical"
        """
        for doc in documents:
            if method == "semantic":
                doc_chunks = chunk_semantic(doc, self.api_key, max_chunk_size=chunk_size)
            elif method == "hierarchical":
                doc_chunks = chunk_hierarchical(doc, max_chunk_size=chunk_size)
            else:  # default: fixed
                doc_chunks = chunk_fixed_size(doc, chunk_size=chunk_size)
            self.chunks.extend(doc_chunks)
        
        # Generate embeddings
        self.embeddings = [get_embedding(chunk, self.api_key) for chunk in self.chunks]
        return len(self.chunks)
    
    def query(self, question: str, k: int = 3) -> Dict:
        """Retrieve relevant chunks and generate answer"""
        # Get query embedding
        query_emb = get_embedding(question, self.api_key)
        
        # Retrieve top-k chunks
        results = retrieve_top_k(query_emb, self.embeddings, self.chunks, k)
        context = "\n\n".join([chunk for chunk, _ in results])
        
        # Generate answer
        messages = [
            {"role": "system", "content": "Answer based only on the provided context."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
        answer = chat_completion(messages, self.api_key)
        
        return {
            "answer": answer,
            "retrieved_chunks": [chunk for chunk, _ in results],
            "scores": [score for _, score in results]
        }

# =============================================================================
# 5. EVALUATION METRICS
# =============================================================================

def precision_recall_f1(retrieved: List[int], relevant: List[int]) -> Dict[str, float]:
    """Calculate precision, recall, F1"""
    tp = len(set(retrieved) & set(relevant))
    precision = tp / len(retrieved) if retrieved else 0
    recall = tp / len(relevant) if relevant else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {"precision": precision, "recall": recall, "f1": f1}

def hit_rate(retrieved_list: List[List[int]], relevant_list: List[List[int]]) -> float:
    """Calculate hit rate (% queries with ≥1 relevant result)"""
    hits = sum(1 for ret, rel in zip(retrieved_list, relevant_list) 
               if set(ret) & set(rel))
    return hits / len(retrieved_list)

def mean_reciprocal_rank(retrieved_list: List[List[int]], relevant_list: List[List[int]]) -> float:
    """Calculate MRR (average 1/rank of first relevant result)"""
    rr_sum = 0
    for retrieved, relevant in zip(retrieved_list, relevant_list):
        for rank, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                rr_sum += 1 / rank
                break
    return rr_sum / len(retrieved_list)

# =============================================================================
# 6. DEMO
# =============================================================================

if __name__ == "__main__":
    import os
    
    # Sample documents
    docs = [
        "Python is a high-level programming language created by Guido van Rossum in 1991. It emphasizes code readability and simplicity.",
        "Machine learning enables systems to learn from data without explicit programming. It includes supervised, unsupervised, and reinforcement learning.",
        "RAG combines retrieval with generation for accurate, context-grounded answers. It retrieves relevant documents before generating responses.",
        "Vector databases store embeddings and enable efficient similarity search. They are crucial for modern RAG systems."
    ]
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY environment variable")
        exit(1)
    
    print("=== Testing Different Chunking Methods ===\n")
    
    # Test each chunking method
    for method in ["fixed", "hierarchical", "semantic"]:
        print(f"--- {method.upper()} Chunking ---")
        rag = SimpleRAG(api_key)
        num_chunks = rag.index_documents(docs, chunk_size=150, method=method)
        print(f"Indexed {num_chunks} chunks using {method} method")
        
        result = rag.query("What is RAG?", k=2)
        print(f"Answer: {result['answer'][:100]}...")
        print(f"Top score: {result['scores'][0]:.4f}\n")
    
    # Evaluation example
    print("--- Evaluation Metrics ---")
    retrieved = [[0, 1, 2], [1, 2, 3]]
    relevant = [[0, 1], [2, 3]]
    
    metrics = precision_recall_f1(retrieved[0], relevant[0])
    print(f"Precision/Recall/F1: {metrics}")
    print(f"Hit Rate: {hit_rate(retrieved, relevant):.4f}")
    print(f"MRR: {mean_reciprocal_rank(retrieved, relevant):.4f}")