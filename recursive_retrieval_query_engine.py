import camelot
import os
from dotenv import load_dotenv
load_dotenv()

# https://en.wikipedia.org/wiki/The_World%27s_Billionaires
from llama_index.core import VectorStoreIndex
from llama_index.experimental.query_engine import PandasQueryEngine
from llama_index.core.schema import IndexNode
from llama_index.llms.openai import OpenAI

from llama_index.readers.file import PyMuPDFReader
from typing import List

from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings

Settings.llm = OpenAI(model="gpt-3.5-turbo")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

file_path = "billionaires_page.pdf"

# initialize PDF reader
reader = PyMuPDFReader()

docs = reader.load(file_path)

# use camelot to parse tables
def get_tables(path: str, pages: List[int]):
    table_dfs = []
    for page in pages:
        table_list = camelot.read_pdf(path, pages=str(page))
        table_df = table_list[0].df
        table_df = (
            table_df.rename(columns=table_df.iloc[0])
            .drop(table_df.index[0])
            .reset_index(drop=True)
        )
        table_dfs.append(table_df)
    return table_dfs

table_dfs = get_tables(file_path, pages=[3, 25])

# shows list of top billionaires in 2023
table_dfs[0]

# shows list of top billionaires
table_dfs[1]


# Create Pandas Query Engines
# We create a pandas query engine over each structured table.

# These can be executed on their own to answer queries about each table.

# WARNING: This tool provides the LLM access to the eval function. Arbitrary code execution is possible on the 
# machine running this tool. While some level of filtering is done on code, this tool is not recommended to be used in a 
# production setting without heavy sandboxing or virtual machines

# define query engines over these tables
llm = OpenAI(model="gpt-4")

df_query_engines = [
    PandasQueryEngine(table_df, llm=llm) for table_df in table_dfs
]

response = df_query_engines[0].query(
    "What's the net worth of the second richest billionaire in 2023?"
)
print(str(response))

# $180 billion

response = df_query_engines[1].query(
    "How many billionaires were there in 2009?"
)
print(str(response))

# 793

# Build Vector Index
# Build vector index over the chunked document as well as over the additional IndexNode objects linked to the tables.

from llama_index.core import Settings

doc_nodes = Settings.node_parser.get_nodes_from_documents(docs)

# define index nodes
summaries = [
    (
        "This node provides information about the world's richest billionaires"
        " in 2023"
    ),
    (
        "This node provides information on the number of billionaires and"
        " their combined net worth from 2000 to 2023."
    ),
]

df_nodes = [
    IndexNode(text=summary, index_id=f"pandas{idx}")
    for idx, summary in enumerate(summaries)
]

df_id_query_engine_mapping = {
    f"pandas{idx}": df_query_engine
    for idx, df_query_engine in enumerate(df_query_engines)
}

# construct top-level vector index + query engine
vector_index = VectorStoreIndex(doc_nodes + df_nodes)
vector_retriever = vector_index.as_retriever(similarity_top_k=1)

# Use RecursiveRetriever in our RetrieverQueryEngine
# We define a RecursiveRetriever object to recursively retrieve/query nodes. We then put this in our RetrieverQueryEngine 
# along with a ResponseSynthesizer to synthesize a response.

# We pass in mappings from id to retriever and id to query engine. We then pass in a root id representing the retriever 
# we query first.

# baseline vector index (that doesn't include the extra df nodes).
# used to benchmark
vector_index0 = VectorStoreIndex(doc_nodes)
vector_query_engine0 = vector_index0.as_query_engine()

from llama_index.core.retrievers import RecursiveRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import get_response_synthesizer

recursive_retriever = RecursiveRetriever(
    "vector",
    retriever_dict={"vector": vector_retriever},
    query_engine_dict=df_id_query_engine_mapping,
    verbose=True,
)

response_synthesizer = get_response_synthesizer(response_mode="compact")

query_engine = RetrieverQueryEngine.from_args(
    recursive_retriever, response_synthesizer=response_synthesizer
)

response = query_engine.query(
    "What's the net worth of the second richest billionaire in 2023?"
)

response.source_nodes[0].node.get_content()

# "Query: What's the net worth of the second richest billionaire in 2023?\nResponse: $180\xa0billion"

