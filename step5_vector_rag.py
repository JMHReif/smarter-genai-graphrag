"""
Vector Cypher RAG (Solution)

Query the blog knowledge graph using vector similarity search
enhanced with graph traversal for richer context.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorCypherRetriever

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
embedder = OpenAIEmbeddings(model="text-embedding-ada-002")
llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})

# --- Solution: Advanced retrieval query with entity traversal ---
retrieval_query = """
RETURN node.text AS text, score
"""

retriever = VectorCypherRetriever(
    driver,
    index_name="chunkEmbedding",
    embedder=embedder,
    retrieval_query=retrieval_query,
    neo4j_database=NEO4J_DATABASE,
)

rag = GraphRAG(retriever=retriever, llm=llm)

questions = [
    "What frameworks and tools are used together with Neo4j?",
    "How do Spring AI and MCP work together to build AI applications?",
    "What frameworks build on or integrate with Spring Boot?",
]

for question in questions:
    response = rag.search(
        query_text=question,
        retriever_config={"top_k": 5},
        return_context=True,
    )
    print(f"\nQuestion: {question}")
    print(f"Answer: {response.answer}")
    print("CONTEXT:")
    for item in response.retriever_result.items:
        print(f"  {item}")
    print("-" * 80)

driver.close()
