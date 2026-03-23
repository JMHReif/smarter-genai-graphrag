"""
Text-to-Cypher RAG (Solution)

Query the blog knowledge graph using natural language
converted to Cypher queries.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.generation import GraphRAG, RagTemplate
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

    "USER INPUT: 'How many blog posts are there per year?' "
    "QUERY: MATCH (b:BlogPost) RETURN b.year AS year, count(b) AS postCount ORDER BY year DESC",

    "USER INPUT: 'Which blog posts mention $technology?' "
    "QUERY: MATCH (b:BlogPost)<-[:FROM_BLOG]-(d:Document)<-[:FROM_DOCUMENT]-(c:Chunk)<-[:FROM_CHUNK]-(e) WHERE toLower(e.name) CONTAINS toLower($technology) RETURN DISTINCT b.title AS title, b.url AS url, b.date AS date",

    "USER INPUT: 'Which frameworks use $database?' "
    "QUERY: MATCH (f:Framework)-[:USES]->(d:Database) WHERE toLower(d.name) CONTAINS toLower($database) RETURN f.name AS framework",

    "USER INPUT: 'What does $framework build on?' "
    "QUERY: MATCH (f:Framework)-[:BUILDS_ON]->(base:Framework) WHERE toLower(f.name) CONTAINS toLower($framework) RETURN base.name AS builtOn",

    "USER INPUT: 'Which frameworks implement $pattern?' "
    "QUERY: MATCH (f:Framework)-[:IMPLEMENTS]->(p:Pattern) WHERE toLower(p.name) CONTAINS toLower($pattern) RETURN f.name AS framework",
]

retriever = Text2CypherRetriever(
    driver=driver,
    llm=llm,
    neo4j_database=NEO4J_DATABASE,
    neo4j_schema=neo4j_schema,
    examples=examples,
)

prompt_template = RagTemplate(
    template="""Answer the question using only the data provided in the context below.
If the context does not contain enough information to answer, say "I don't have that information."
Do not add any information beyond what is in the context.

Context:
{context}

Question: {query_text}

Answer:
""",
    expected_inputs=["context", "query_text"],
)

rag = GraphRAG(retriever=retriever, llm=llm, prompt_template=prompt_template)

questions = [
    "How many blog posts were published in 2025?",
    "What does Spring AI build on?",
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
