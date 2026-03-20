"""
Index Setup

Create vector indexes in Neo4j needed for RAG retrieval steps.
Run this once after loading data with step4_kg_structured_builder.py.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.indexes import create_vector_index

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

create_vector_index(
    driver,
    name="chunkEmbedding",
    label="Chunk",
    embedding_property="embedding",
    dimensions=1536,
    similarity_fn="cosine",
    neo4j_database=NEO4J_DATABASE,
)
print("Vector index 'chunkEmbedding' created.")

driver.close()
