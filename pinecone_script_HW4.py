import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    print("❌ Error: PINECONE_API_KEY not found.")
    print("\nPlease add your Pinecone API key to the .env file:")
    print("  PINECONE_API_KEY=your-api-key-here")
    sys.exit(1)

# Initialize Pinecone client
pc = Pinecone(api_key=api_key)

# Create an index
index_name = "motorcycle-types-hw4"

if not pc.has_index(index_name):
    pc.create_index_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",
        embed={
            "model":"llama-text-embed-v2",
            "field_map":{"text": "chunk_text"}
        }
    )


# Upsert data into the index
index = pc.Index(index_name)  

records = [
    { "_id": "rec1", "chunk_text": "Modern Classics are motorcycles that are designed to look like classic or vintage bikes but are built with modern technology such as the Triumph Bonneville.", "category": "modern classic" },
    { "_id": "rec2", "chunk_text": "The Kawasaki W800 is a retro-styled motorcycle that combines classic 1960s-era aesthetics with modern technology.", "category": "modern classic" },
    { "_id": "rec3", "chunk_text": "Cruiser motorcycles are characterized by a lower seat height, a relaxed, feet-forward riding position, and a classic style, e.g., Harley Davidson.", "category": "cruiser" },
    { "_id": "rec4", "chunk_text": "The Honda Rebel is a line of cruisers known for their modern bobber styling and user-friendly design.", "category": "cruiser" },
    { "_id": "rec5", "chunk_text": "Off-road motorcycles are designed for riding on unpaved terrain and include types like dirt bikes, enduro bikes, and dual-sport bikes such as the Honda CRF450R.", "category": "off-road" },
    { "_id": "rec6", "chunk_text": "The Yamaha WR450F is a dual-sport motorcycle that is designed for both on-road and off-road riding.", "category": "off-road" },
    { "_id": "rec7", "chunk_text": "Blinding acceleration, silent operation, and the outrageous convenience of shift-free riding are some features of the Zero SR/F.", "category": "electric" },
    { "_id": "rec8", "chunk_text": "Honey never spoils due to its low moisture content and acidity.", "category": "electric" },
    { "_id": "rec9", "chunk_text": "A truck is a motor vehicle designed to transport heavy articles, freight, or specialized payloads such as the Ford F-150.", "category": "truck" },
    { "_id": "rec10", "chunk_text": "Whether you're conquering off-road trails, hauling the weight of the world, or seeking the versatility of an SUV, there's a Toyota truck for you.", "category": "truck" }
]

index.upsert_records("ns1", records)
print("✅ Successfully upserted records to index")

# Describe the index stats
print("\n📊 Index Statistics:")
stats = index.describe_index_stats()
print(stats)

query = "Modern Classics motorcycles"

results = index.search(
    namespace="ns1",
    query={
        "top_k": 5,
        "inputs": {
            'text': query
        }
    }
)
# Print the results
print("✅ Successfully queried index")
print(results)

# Rerank the results
print("✅ Successfully reranked results")
reranked_results = index.search(
    namespace="ns1",
    query={
        "top_k": 5,
        "inputs": {
            'text': query
        }
    },
    rerank={
        "model": "bge-reranker-v2-m3",
        "top_n": 5,
        "rank_fields": ["chunk_text"]
    },
    fields=["category", "chunk_text"]
)

print(reranked_results)