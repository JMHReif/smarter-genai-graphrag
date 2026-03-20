"""
Knowledge Graph Builder - Structured (Solution)

Build a fully structured knowledge graph from all blog posts with
defined node types, relationship types, and patterns.
"""
import asyncio
import csv
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.components.types import TextChunks
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

class CleanedTextSplitter(FixedSizeSplitter):
    """FixedSizeSplitter that strips control characters before splitting."""
    async def run(self, text: str) -> TextChunks:
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)
        return await super().run(text)


llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})
embedder = OpenAIEmbeddings(model="text-embedding-ada-002")
text_splitter = CleanedTextSplitter(chunk_size=500, chunk_overlap=100)

# --- Solution: Full schema definition ---
node_types = [
    "Framework",   # e.g., Spring AI, Spring Boot, Quarkus, LangChain
    "Database",    # e.g., Neo4j, MongoDB, Pinecone
    "Protocol",    # e.g., MCP, REST API, GraphQL
    "Concept",     # e.g., RAG, GraphRAG, Vector Embeddings, Knowledge Graph
    "Tool",        # e.g., Docker, Kubernetes, JBang, Maven
    "Language",    # e.g., Java, Python, Cypher
]

relationship_types = [
    "USES",
    "INTEGRATES_WITH",
    "BUILDS_ON",
    "IMPLEMENTS",
]

patterns = [
    ("Framework", "INTEGRATES_WITH", "Framework"),
    ("Framework", "INTEGRATES_WITH", "Database"),
    ("Framework", "INTEGRATES_WITH", "Protocol"),
    ("Framework", "BUILDS_ON", "Framework"),
    ("Framework", "USES", "Language"),
    ("Framework", "USES", "Database"),
    ("Concept", "USES", "Framework"),
    ("Concept", "USES", "Database"),
    ("Tool", "INTEGRATES_WITH", "Framework"),
    ("Framework", "IMPLEMENTS", "Protocol"),
]

kg_builder = SimpleKGPipeline(
    llm=llm,
    driver=neo4j_driver,
    neo4j_database=NEO4J_DATABASE,
    embedder=embedder,
    entities=node_types,
    relations=relationship_types,
    potential_schema=patterns,
    text_splitter=text_splitter,
    from_pdf=True,
)


def extract_title_from_pdf(filepath: str) -> str | None:
    """Extract title from YAML frontmatter in the PDF text."""
    from neo4j_graphrag.experimental.components.pdf_loader import PdfLoader
    import asyncio
    text = PdfLoader.load_file(filepath, __import__('fsspec').filesystem('file'))
    match = re.search(r'^title:\s*["\']?(.+?)["\']?\s*$', text, re.MULTILINE)
    return match.group(1).strip() if match else None


def create_blog_metadata():
    """Create BlogPost nodes from blogs.csv and link to document chunks."""
    with open("data/blogs.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            neo4j_driver.execute_query(
                """
                MERGE (b:BlogPost {url: $url})
                SET b.title = $title,
                    b.date = date($date),
                    b.year = toInteger($year),
                    b.tags = split($tags, ',')
                WITH b,
                     replace(left(split($url, '/blog/')[1], size(split($url, '/blog/')[1])-1), '/', '-') AS slug
                MATCH (d:Document)
                WHERE d.path CONTAINS slug
                MERGE (d)-[:FROM_BLOG]->(b)
                """,
                url=row["url"],
                title=row["title"],
                date=row["date"],
                year=row["year"],
                tags=row["tags"],
                database_=NEO4J_DATABASE,
            )
    print("Blog metadata nodes created and linked.")


async def main():
    data_dir = "data"
    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".pdf"):
            filepath = os.path.join(data_dir, filename)
            print(f"Processing: {filepath}")
            title = extract_title_from_pdf(filepath)
            result = await kg_builder.run_async(
                file_path=filepath,
                document_metadata={"title": title} if title else None,
            )
            print(f"  Result: {result}")

    create_blog_metadata()
    neo4j_driver.close()

asyncio.run(main())
