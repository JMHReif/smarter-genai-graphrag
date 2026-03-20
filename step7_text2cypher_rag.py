"""
Text-to-Cypher RAG (Solution)

Query the blog knowledge graph using natural language
converted to Cypher queries.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import Text2CypherRetriever
from neo4j_graphrag.schema import get_schema

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})
neo4j_schema = get_schema(driver)

# --- Example queries for Text2Cypher ---
examples = [
    "USER INPUT: 'Find a blog post about $topic' "
    "QUERY: MATCH (b:BlogPost) WHERE ANY(tag IN b.tags WHERE toLower(tag) CONTAINS toLower($topic)) RETURN b.title AS title, b.url AS url",

    "USER INPUT: 'What technologies are mentioned in blog posts about $topic?' "
    "QUERY: MATCH (b:BlogPost)<-[:FROM_BLOG]-(d:Document)<-[:FROM_DOCUMENT]-(c:Chunk)<-[:FROM_CHUNK]-(e) WHERE ANY(tag IN b.tags WHERE toLower(tag) CONTAINS toLower($topic)) RETURN DISTINCT e.name AS technology, labels(e) AS type",

    "USER INPUT: 'How many blog posts are there per year?' "
    "QUERY: MATCH (b:BlogPost) RETURN b.year AS year, count(b) AS postCount ORDER BY year DESC",

    "USER INPUT: 'Find a node with the name $name' "
    "QUERY: MATCH (node) WHERE toLower(node.name) CONTAINS toLower($name) RETURN node.name AS name, labels(node) AS labels",

    "USER INPUT: 'What topics does Jennifer write about most?' "
    "QUERY: MATCH (b:BlogPost) UNWIND b.tags AS tag RETURN tag, count(*) AS count ORDER BY count DESC LIMIT 10",

    "USER INPUT: 'Which blog posts mention $technology?' "
    "QUERY: MATCH (b:BlogPost)<-[:FROM_BLOG]-(d:Document)<-[:FROM_DOCUMENT]-(c:Chunk)<-[:FROM_CHUNK]-(e) WHERE toLower(e.name) CONTAINS toLower($technology) RETURN DISTINCT b.title AS title, b.url AS url, b.date AS date",
]

retriever = Text2CypherRetriever(
    driver=driver,
    llm=llm,
    neo4j_database=NEO4J_DATABASE,
    neo4j_schema=neo4j_schema,
    examples=examples,
)

rag = GraphRAG(retriever=retriever, llm=llm)

questions = [
    "How many blog posts did Jennifer write in 2025?",
    "What topics does Jennifer write about most?",
    "Which blog posts mention Spring AI?",
]

for question in questions:
    response = rag.search(query_text=question, return_context=True)
    print(f"\nQuestion: {question}")
    print(f"Answer: {response.answer}")
    print(f"CYPHER: {response.retriever_result.metadata["cypher"]}")
    print("CONTEXT:")
    for item in response.retriever_result.items:
        print(f"  {item}")
    print("-" * 80)

driver.close()
