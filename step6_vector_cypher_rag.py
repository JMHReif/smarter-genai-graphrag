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
OPTIONAL MATCH (node)-[:FROM_DOCUMENT]->(d:Document)-[:FROM_BLOG]->(b:BlogPost)
OPTIONAL MATCH (node)<-[rel]-(e1)
WITH node, score, b, e1
ORDER BY e1.name
LIMIT 10
WITH node, score, b,
     collect(DISTINCT e1) AS entityNodes,
     collect(DISTINCT e1.name) AS entities
UNWIND CASE WHEN entityNodes = [] THEN [null] ELSE entityNodes END AS e1
OPTIONAL MATCH (e1)-[r:USES|BUILDS_ON|IMPLEMENTS]-(e2)
WITH node, score, b, entities,
     collect(DISTINCT CASE WHEN e1 IS NOT NULL AND e2 IS NOT NULL
             THEN e1.name + ' -[' + type(r) + ']- ' + e2.name END) AS relationships
RETURN node.text AS text,
       score,
       b.title AS blogTitle,
       b.url AS blogUrl,
       b.tags AS tags,
       entities,
       relationships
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
    "What technologies does Spring AI depend on or build upon?",
    "Which frameworks and tools are connected to Neo4j in the knowledge graph?",
    "What patterns and concepts are implemented by frameworks in the blogs?",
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
