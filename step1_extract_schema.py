"""
Schema Extraction

Use an LLM to automatically extract a schema from blog post text.
This helps understand what entities and relationships exist in the content
before building a knowledge graph.
"""
import asyncio
from dotenv import load_dotenv
load_dotenv()
from neo4j_graphrag.experimental.components.schema import SchemaFromTextExtractor
from neo4j_graphrag.llm import OpenAILLM

schema_extractor = SchemaFromTextExtractor(
    llm=OpenAILLM(model_name="gpt-4o-mini", model_params={"temperature": 0})
)

# Sample text from a blog post about Spring AI + MCP
text = """
When text-to-query approaches emerged, particularly text2cypher, the possibilities
expanded. The Model Context Protocol (MCP) further expanded possibilities by offering
reusable methods for consistent connections to various technologies and services.
This post explores building an application supporting text-to-cypher through the
Neo4j MCP Cypher server, Ollama local LLM, and Spring AI. Neo4j provides multiple
MCP servers, with the Cypher server offering three tools: retrieving the database
schema, executing read queries, and executing write queries.
"""

extracted_schema = asyncio.run(schema_extractor.run(text=text))
print("Extracted Schema:")
print(extracted_schema)
