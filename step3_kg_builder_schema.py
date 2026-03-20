"""
Knowledge Graph Builder - With Schema (Solution)

Build a knowledge graph with defined node types to constrain
entity extraction to blog-relevant categories.
"""
import asyncio
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.experimental.components.pdf_loader import PdfLoader
from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.components.entity_relation_extractor import LLMEntityRelationExtractor
from neo4j_graphrag.experimental.components.schema import SchemaBuilder, NodeType
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})
embedder = OpenAIEmbeddings(model="text-embedding-ada-002")
text_splitter = FixedSizeSplitter(chunk_size=500, chunk_overlap=100)

# --- Solution: Node types for blog content ---
node_types = [
    "Technology",   # e.g., Neo4j, Spring Boot, Docker, MongoDB
    "Concept",      # e.g., RAG, Vector Embeddings, Knowledge Graphs
    "Tool",         # e.g., JBang, Homebrew, Git, Maven
    "Framework",    # e.g., Spring AI, Quarkus, LangChain
    "Language",     # e.g., Java, Python, Cypher
    "Platform",     # e.g., Kubernetes, GitHub, Pinecone
    "Pattern",      # e.g., Microservices, OGM, REST API
]

kg_builder = SimpleKGPipeline(
    llm=llm,
    driver=neo4j_driver,
    neo4j_database=NEO4J_DATABASE,
    embedder=embedder,
    entities=node_types,
    text_splitter=text_splitter,
    from_pdf=True,
)

pdf_file = "data/2025-spring-ai-mcp.pdf"

async def main():
    print(f"Processing: {pdf_file}")
    # result = await kg_builder.run_async(file_path=filepath)
    # print(f"  Result: {result}")
    # neo4j_driver.close()

    ### DEMO PURPOSES ONLY - NO LOAD!
    loader = PdfLoader()
    doc = await loader.run(filepath=pdf_file)

    chunks = await text_splitter.run(text=doc.text)

    schema = SchemaBuilder.create_schema_model(
        node_types=[NodeType(label=n) for n in node_types]
    )

    extractor = LLMEntityRelationExtractor(llm=llm, create_lexical_graph=False)
    graph = await extractor.run(chunks=chunks, schema=schema)

    node_labels = {}
    for node in graph.nodes:
        node_labels[node.label] = node_labels.get(node.label, 0) + 1

    rel_types = {}
    for rel in graph.relationships:
        rel_types[rel.type] = rel_types.get(rel.type, 0) + 1

    print(f"\nTotal nodes: {len(graph.nodes)}")
    for label, count in sorted(node_labels.items()):
        print(f"  {label}: {count}")

    print(f"\nTotal relationships: {len(graph.relationships)}")
    for rel_type, count in sorted(rel_types.items()):
        print(f"  {rel_type}: {count}")

asyncio.run(main())
