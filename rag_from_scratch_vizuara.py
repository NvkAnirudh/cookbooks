#!/usr/bin/env python
# coding: utf-8

# In[2]:


import os
import requests

pdf_path = "../data/data_source.pdf"

if not os.path.exists(pdf_path):
    print("File not found")

    url = "https://pressbooks.oer.hawaii.edu/humannutrition2/open/download?type=pdf"

    filename = pdf_path

    response = requests.get(url)

    if response.status_code == 200:
        with open(filename, "wb") as f:
            f.write(response.content)
        print("File downloaded successfully")
    else:
        print("Failed to download file")
else:
    print("File already exists")


# In[3]:


import fitz
from tqdm.auto import tqdm

def text_formatter(text: str) -> str:
    """Performs basic text formatting operations."""
    cleaned_text = text.replace("\n", "").replace("\t", "").strip()
    return cleaned_text

def open_and_read_pdf(pdf_path: str) -> list[dict]:
    """Opens a PDF file and reads its content."""
    doc = fitz.open(pdf_path)
    pages_and_texts = []
    for page_number, page in tqdm(enumerate(doc)):
        text = page.get_text("text")
        text = text_formatter(text)
        pages_and_texts.append({
            "page_number": page_number - 41,
            "page_char_count": len(text),
            "page_word_count": len(text.split(" ")),
            "page_sentence_count": len(text.split(". ")),
            "page_token_count": len(text) / 4,
            "text": text
        })
    return pages_and_texts

pages_and_texts = open_and_read_pdf(pdf_path)
pages_and_texts[:2]
    


# In[4]:


import random
random.sample(pages_and_texts, 3)


# In[5]:


import pandas as pd
df = pd.DataFrame(pages_and_texts)
df.head()


# In[6]:


df.describe().round(2)


# # Chunking Strategies
# 
# ### 1. Fixed-size Chunking

# In[7]:


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Chunks text into smaller segments with overlap."""
    if not text:
          return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Only look for word boundary if not at the end
        if end < text_length:
            # Search for last space in a small window before end
            search_start = max(start, end - 50)  # Only search last 50 chars
            last_space = text.rfind(' ', search_start, end)
            if last_space > start:
                end = last_space + 1  # Include the space

        chunks.append(text[start:end].strip())

        # Move start forward with overlap
        start = end - chunk_overlap

        # Prevent getting stuck
        if start <= 0 or start >= text_length - chunk_overlap:
            if end >= text_length:
                break
            start = max(end - chunk_overlap, start + 1)

    return chunks

def chunk_pdf_pages(pages_and_texts: list, chunk_size: int = 500) -> list[dict]:
    """Chunks PDF pages into smaller segments with overlap."""
    all_chunks = []
    for page in pages_and_texts:
        page_number = page["page_number"]
        page_text = page["text"]
        chunks = chunk_text(page_text, chunk_size, chunk_overlap=50)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "page_number": page_number,
                "chunk_number": i,
                "chunk_char_count": len(chunk),
                "chunk_word_count": len(chunk.split(" ")),
                "chunk_sentence_count": len(chunk.split(". ")),
                "chunk_token_count": len(chunk) / 4,
                "chunk_text": chunk
            })
    return all_chunks

chunked_pages = chunk_pdf_pages(pages_and_texts, chunk_size=500)
print(f"Total number of chunks: {len(chunked_pages)}")
print(f"First chunk (page {chunked_pages[0]['page_number']}): {chunked_pages[0]['chunk_text'][:200]}...")


# ### 2. Semantic Chunking

# In[8]:


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import nltk
nltk.download('punkt', quiet=True)


# In[9]:


semantic_model = SentenceTransformer("all-MiniLM-L6-v2")


# In[12]:


def semantic_chunk_text(text: str, similarity_threshold: float = 0.8, max_tokens: int = 500) -> list:
    """Chunk text into smaller segments based on semantic similarity."""
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return []

    embeddings = semantic_model.encode(sentences)

    chunks = []
    current_chunk = [sentences[0]]
    current_embedding = embeddings[0]

    for i in range(1, len(sentences)):
        sim = cosine_similarity([current_embedding], [embeddings[i]])[0][0]
        chunk_token_count = len(" ".join(current_chunk)) // 4

        if sim >= similarity_threshold and chunk_token_count < max_tokens:
            current_chunk.append(sentences[i])
            current_embedding = np.mean([current_embedding, embeddings[i]], axis=0)
        else:
            chunks.append(current_chunk)
            current_chunk = [sentences[i]]
            current_embedding = embeddings[i]

    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def semantic_chunk_pdf_pages(pages_and_texts: list, similarity_threshold: float = 0.8, max_tokens: int = 500) -> list[dict]:
    """Chunks PDF pages into smaller segments with overlap."""
    all_chunks = []
    for page in pages_and_texts:
        page_number = page["page_number"]
        page_text = page["text"]
        chunks = semantic_chunk_text(page_text, similarity_threshold, max_tokens)
        for i, chunk in enumerate(chunks):
            chunk_text = " ".join(chunk)
            all_chunks.append({
                "page_number": page_number,
                "chunk_number": i,
                "chunk_char_count": len(chunk_text),
                "chunk_word_count": len(chunk_text.split(" ")),
                "chunk_sentence_count": len(chunk),
                "chunk_token_count": len(chunk_text) / 4,
                "chunk_text": chunk_text
            })
    return all_chunks

chunked_pages = semantic_chunk_pdf_pages(pages_and_texts, similarity_threshold=0.8, max_tokens=500)
print(f"Total number of chunks: {len(chunked_pages)}")
print(f"First chunk (page {chunked_pages[0]['page_number']}): {chunked_pages[0]['chunk_text'][:200]}...")


# ### 3. Recursive chunking

# In[13]:


import nltk
from tqdm.auto import tqdm
nltk.download("punkt")

def recursive_chunk_text(text: str, max_chunk_size: int = 1000, min_chunk_size: int = 100) -> list:
    """Recursively chunk text into smaller segments."""
    def split_chunk(chunk: list) -> list:
        # base case
        if len(chunk) <= max_chunk_size:
            return [chunk]
        
        sections = chunk.split("\n\n")
        if len(sections) > 1:
            results = []
            for section in sections:
                if section.strip():
                    results.extend(split_chunk(section))
            return results

        sections = chunk.split("\n")
        if len(sections) > 1:
            results = []
            for section in sections:
                if section.strip():
                    results.extend(split_chunk(section))
            return results
        
        # if we get here, we need to split the chunk into smaller chunks
        sentences = nltk.sent_tokenize(chunk)
        chunks, current_chunk, current_size = [], [], 0
        for sentence in sentences:
            if current_size + len(sentence) > max_chunk_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_size = len(sentence)
            else:
                current_chunk.append(sentence)
                current_size += len(sentence)

        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks
    
    return split_chunk(text)

def recursive_chunk_pdf_pages(pages_and_texts: list, max_chunk_size: int = 1000, min_chunk_size: int = 100) -> list[dict]:
    """Chunks PDF pages into smaller segments with overlap."""
    all_chunks = []
    for page in pages_and_texts:
        page_number = page["page_number"]
        page_text = page["text"]
        chunks = recursive_chunk_text(page_text, max_chunk_size, min_chunk_size)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "page_number": page_number,
                "chunk_number": i,
                "chunk_char_count": len(chunk),
                "chunk_word_count": len(chunk.split(" ")),
                "chunk_sentence_count": len(chunk),
                "chunk_token_count": len(chunk) / 4,
                "chunk_text": chunk
            })
    return all_chunks

chunked_pages = recursive_chunk_pdf_pages(pages_and_texts, max_chunk_size=500, min_chunk_size=100)
print(f"Total number of chunks: {len(chunked_pages)}")
print(f"First chunk (page {chunked_pages[0]['page_number']}): {chunked_pages[0]['chunk_text'][:200]}...")    


# In[ ]:




