import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

# Test OpenAI API key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key == "sk-":
    print("WARNING: OPENAI_API_KEY is not set")
else:
    print(f"OpenAI API key: {api_key[:8]}...")

# Test Neo4j connection
uri = os.getenv("NEO4J_URI")
username = os.getenv("NEO4J_USERNAME")
password = os.getenv("NEO4J_PASSWORD")

try:
    driver = GraphDatabase.driver(uri, auth=(username, password))
    driver.verify_connectivity()
    print(f"Connected to Neo4j at {uri}")
    driver.close()
except Exception as e:
    print(f"Failed to connect to Neo4j: {e}")
