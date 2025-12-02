#!/usr/bin/env python
# coding: utf-8

# # Building a RAG System from scratch
# 
# Reference: https://huggingface.co/blog/ngxson/make-your-own-rag
# 
# In this example, we will write a simple Python implement of RAG.
# 
# To run the models, we will use ollama, a command line tool that allows you to run models from Hugging Face.
# 
# For the models, let's use the following:
# 
# Embedding model: hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
# Language model: hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
# 
# And for the dataset, we will use a simple list of facts about cat. Each fact will be considered as a chunk in the indexing phrase.

# ### Download ollama and models
# 
# First, let's start by installing ollama from project's website: ollama.com
# 
# After installed, open a terminal and run the following command to download the required models:
# 
# ```
# ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
# ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
# ```

# ## Load the Dataset
# 
# data: https://huggingface.co/ngxson/demo_simple_rag_py/blob/main/cat-facts.txt

# In[4]:


dataset = []
with open("data/cat-facts.txt", "r") as f:
    dataset = f.readlines()
    print(f'Loaded {len(dataset)} lines.')


# ## Implement the Vector Database

# In[8]:


import ollama

embed_model = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
llm = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

# vector_db -> (chunk, embedding)
# embedding -> list of floats: [0.1, 0.04, ...]
vector_db = []

def indexing(chunk):
    embedding = ollama.embed(model=embed_model, input=chunk)['embeddings'][0]
    vector_db.append((chunk, embedding))


# For simplicity, lets consider each line in the dataset as a chunk.

# In[10]:


for i, chunk in enumerate(dataset):
    indexing(chunk)
    print(f'Indexed chunk {i+1}/{len(dataset)} to vector database.')


# In[13]:


vector_db[0]


# ## Implement the Retrieval
# 
# Next, let's implement the retrieval function that takes a query and returns the top N most relevant chunks based on cosine similarity. We can imagine that the higher the cosine similarity between the two vectors, the "closer" they are in the vector space. This means they are more similar in terms of meaning.

# In[15]:


import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# or (without numpy)
# def cosine_similarity(a, b):
#     dot_product = sum(a[i] * b[i] for i in range(len(a)))
#     norm_a = sum([x ** 2 for x in a]) ** 0.5
#     norm_b = sum([x ** 2 for x in b]) ** 0.5
#     return dot_product / (norm_a * norm_b)


# In[16]:


def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=embed_model, input=query)['embeddings'][0]

    similarities = []
    for chunk, embedding in vector_db:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    return sorted(similarities, key=lambda x: x[1], reverse=True)[:top_n]


# ## Generation Phase

# In[18]:


input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)

print('Retrieved knowledge:')
for chunk, similarity in retrieved_knowledge:
  print(f' - (similarity: {similarity:.2f}) {chunk}')

instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{' '.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])}
'''


# In[20]:


stream = ollama.chat(
  model=llm,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': input_query},
  ],
  stream=True,
)

# print the response from the chatbot in real-time
print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)


# In[ ]:




