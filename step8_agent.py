"""
AI Agent (Solution)

An AI agent with three tools for querying the blog knowledge graph:
schema inspection, vector search, and text-to-Cypher.
"""
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import Text2CypherRetriever, VectorCypherRetriever
from neo4j_graphrag.schema import get_schema

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
model = init_chat_model("gpt-4o-mini", model_provider="openai")
neo4j_schema = get_schema(driver)
t2c_llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})


# Tool 1: Get database schema
def get_schema() -> str:
    """Returns the current node labels, relationship types, and property keys
    of the Neo4j blog knowledge graph. Call this before query_database to
    ensure generated Cypher uses accurate node and relationship names."""
    records, _, _ = driver.execute_query(
        "CALL db.schema.visualization()",
        database_=NEO4J_DATABASE,
    )
    schema_parts = []
    for record in records:
        schema_parts.append(str(record.data()))
    return "\n".join(schema_parts) if schema_parts else "No schema found"


# Tool 2: Vector search + graph traversal over blog content
def search_blogs(query: str) -> str:
    """Finds semantically similar blog content using vector search.
    Best for open-ended questions about what a blog post says, explains,
    or covers — e.g. 'what does Jennifer write about GraphRAG?'
    Returns the top 5 matching text chunks with their source blog post and entities."""
    embedder = OpenAIEmbeddings(model="text-embedding-ada-002")
    retrieval_query = """
    OPTIONAL MATCH (node)-[:FROM_DOCUMENT]->(d:Document)-[:FROM_BLOG]->(b:BlogPost)
    OPTIONAL MATCH (node)<-[:FROM_CHUNK]-(e)
    WITH node, score, b,
         collect(DISTINCT e.name) AS entities
    RETURN node.text AS text,
           score,
           b.title AS blogTitle,
           b.url AS blogUrl,
           entities
    """
    retriever = VectorCypherRetriever(
        driver,
        index_name="chunkEmbedding",
        embedder=embedder,
        retrieval_query=retrieval_query,
        neo4j_database=NEO4J_DATABASE,
    )
    result = retriever.search(query_text=query, top_k=5)
    return str([item.content for item in result.items])


# Tool 3: Query database with natural language
def query_database(question: str) -> str:
    """Translates a natural language question into Cypher and queries the knowledge graph.
    Best for structured lookups: counting posts, listing titles or URLs, filtering by tag
    or year, finding which blog posts mention a specific technology, or traversing
    relationships between entities. Prefer this over search_blogs when the question
    has a definite, enumerable answer.
    IMPORTANT: You MUST relay every item in Results to the user.
    Do NOT filter or omit any results."""
    examples = [
        "USER INPUT: 'Could you find a blog post about $topic' "
        "QUERY: MATCH (b:BlogPost) WHERE ANY(tag IN b.tags WHERE toLower(tag) CONTAINS toLower($topic)) RETURN DISTINCT b.title AS title, b.url AS url",

        "USER INPUT: 'What technologies are mentioned in blog posts about $topic?' "
        "QUERY: MATCH (b:BlogPost)<-[:FROM_BLOG]-(d:Document)<-[:FROM_DOCUMENT]-(c:Chunk)<-[:FROM_CHUNK]-(e) WHERE ANY(tag IN b.tags WHERE toLower(tag) CONTAINS toLower($topic)) RETURN DISTINCT e.name AS technology, labels(e) AS type",

        "USER INPUT: 'How many blog posts are there per year?' "
        "QUERY: MATCH (b:BlogPost) RETURN b.year AS year, count(b) AS postCount ORDER BY year DESC",

        "USER INPUT: 'What topics are covered most?' "
        "QUERY: MATCH (b:BlogPost) UNWIND b.tags AS tag RETURN tag, count(*) AS count ORDER BY count DESC LIMIT 10",

        "USER INPUT: 'Which blog posts mention $technology?' "
        "QUERY: MATCH (b:BlogPost)<-[:FROM_BLOG]-(d:Document)<-[:FROM_DOCUMENT]-(c:Chunk)<-[:FROM_CHUNK]-(e) WHERE toLower(e.name) CONTAINS toLower($technology) RETURN DISTINCT b.title AS title, b.url AS url, b.date AS date",
    ]
    retriever = Text2CypherRetriever(
        driver=driver, llm=t2c_llm, neo4j_database=NEO4J_DATABASE,
        neo4j_schema=neo4j_schema, examples=examples,
    )
    result = retriever.search(query_text=question)
    cypher = result.metadata.get("cypher", "")
    items = [item.content for item in result.items]
    return f"Cypher: {cypher}\nTotal results: {len(items)}\nResults (list every one):\n" + "\n".join(f"- {item}" for item in items)


# --- Solution: Agent with all three tools ---
system_prompt = (
    "You are an assistant for querying a blog knowledge graph. "
    "Always call get_schema before calling query_database so you have "
    "the current schema available when generating Cypher queries. "
    "When a tool returns results, you MUST copy and list EVERY item from the Results section "
    "in your response — do not filter or omit any results. "
    "If the tool returns 5 items, list all 5. If it returns 10, list all 10."
)
agent = create_react_agent(model, tools=[get_schema, search_blogs, query_database], prompt=system_prompt)

print("Blog Knowledge Graph Agent")
print("Ask questions about Jennifer's blog posts. Type 'quit' to exit.\n")

while True:
    question = input("You: ")
    if question.lower() in ("quit", "exit", "q"):
        break

    tools_called = []
    for chunk in agent.stream({"messages": [("human", question)]}):
        if "agent" in chunk:
            for message in chunk["agent"]["messages"]:
                if hasattr(message, "tool_calls") and message.tool_calls:
                    for tc in message.tool_calls:
                        tools_called.append(tc["name"])
                        print(f"[Tool called: {tc['name']}]")
                if hasattr(message, "content") and message.content:
                    print(f"\nAgent: {message.content}")
    print(f"\n[Tools used for this question: {tools_called}]")

driver.close()
