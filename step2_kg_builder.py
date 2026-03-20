"""
Knowledge Graph Builder - Basic (Solution)

Build a knowledge graph from blog posts using the
neo4j-graphrag SimpleKGPipeline.
"""
import asyncio
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.experimental.components.pdf_loader import PdfLoader
from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.components.entity_relation_extractor import LLMEntityRelationExtractor
from neo4j_graphrag.llm import OpenAILLM

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

llm = OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})
embedder = OpenAIEmbeddings(model="text-embedding-ada-002")

# --- Solution: Process a single blog post ---
pdf_file = "data/2025-spring-ai-mcp.pdf"

kg_builder = SimpleKGPipeline(
    llm=llm,
    driver=neo4j_driver,
    neo4j_database=NEO4J_DATABASE,
    embedder=embedder,
    from_pdf=True,
)

async def main():
    print(f"Processing: {pdf_file}")

    # result = await kg_builder.run_async(file_path=pdf_file)
    # print(f"Result: {result}")

    # neo4j_driver.close()

    ### DEMO PURPOSES ONLY - NO LOAD!
    # Load PDF
    loader = PdfLoader()
    doc = await loader.run(filepath=pdf_file)

    # Split into chunks
    splitter = FixedSizeSplitter(chunk_size=500, chunk_overlap=100)
    chunks = await splitter.run(text=doc.text)

    # Extract entities and relations (no Neo4j write)
    extractor = LLMEntityRelationExtractor(llm=llm, create_lexical_graph=False)
    graph = await extractor.run(chunks=chunks)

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
