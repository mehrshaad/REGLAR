# chromadb_inspector.py
# Script to inspect and retrieve data from ChromaDB
# pip install pandas tabulate
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import pandas as pd
from tabulate import tabulate
import json
from typing import Dict, List, Any

# Configuration - MUST MATCH YOUR ORIGINAL SETUP
CHROMA_DB_PATH = './Data/2WikiMultihopQA/ChromaDB-full-label'
COLLECTION_NAME = 'rag'

def setup_chromadb_for_inspection(db_path: str, collection_name: str):
    """
    Connect to existing ChromaDB collection for inspection.
    """
    try:
        # Create persistent client
        client = chromadb.PersistentClient(path=db_path)
        print(f"✓ Connected to ChromaDB at: {db_path}")

        # Initialize embedding function (same as original)
        embedding_function = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        # Get the collection
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function
        )

        print(f"✓ Collection '{collection_name}' loaded successfully")
        print(f"  Total documents in collection: {collection.count()}")
        print(f"  Collection metadata: {collection.metadata}")

        return client, collection

    except Exception as e:
        print(f"✗ Error connecting to ChromaDB: {e}")
        raise

def get_first_n_chunks(collection, n: int = 5, include_embeddings: bool = False):
    """
    Retrieve the first N chunks from ChromaDB.
    
    Args:
        collection: ChromaDB collection object
        n: Number of chunks to retrieve
        include_embeddings: Whether to include embedding vectors (can be large)
    
    Returns:
        Dictionary containing chunks data
    """
    print(f"\n{'='*60}")
    print(f"Retrieving first {n} chunks from collection...")
    print(f"{'='*60}")

    try:
        # Get all documents with their metadata
        results = collection.get(
            limit=n,
            include=["documents", "metadatas", "embeddings"] if include_embeddings else ["documents", "metadatas"]
        )

        # Count the actual number retrieved
        actual_count = len(results['ids'])
        print(f"✓ Retrieved {actual_count} chunks")

        if actual_count == 0:
            print("✗ No documents found in collection!")
            return None

        return results

    except Exception as e:
        print(f"✗ Error retrieving chunks: {e}")
        return None

def display_chunks_data(chunks_data: Dict[str, List[Any]]):
    """
    Display chunks data in a readable format.
    """
    if not chunks_data:
        print("No data to display.")
        return

    ids = chunks_data.get('ids', [])
    documents = chunks_data.get('documents', [])
    metadatas = chunks_data.get('metadatas', [])
    embeddings = chunks_data.get('embeddings', [])

    print(f"\n{'='*80}")
    print("CHROMADB CHUNKS INSPECTION")
    print(f"{'='*80}")

    for i, (chunk_id, doc_content, metadata) in enumerate(zip(ids, documents, metadatas)):
        print(f"\n{'─'*80}")
        print(f"CHUNK #{i+1}")
        print(f"{'─'*80}")

        # Basic Info
        print(f"\n📋 BASIC INFORMATION:")
        print(f"   ID: {chunk_id}")
        print(f"   Document Index: {metadata.get('doc_index', 'N/A')}")

        # Metadata
        print(f"\n📊 METADATA:")
        for key, value in metadata.items():
            print(f"   {key}: {value}")

        # Content
        print(f"\n📄 CONTENT:")
        print(f"   Length: {len(doc_content)} characters")
        print(f"   Preview: {doc_content[:200]}..." if len(doc_content) > 200 else f"   Content: {doc_content}")
        print(f"   Full Content:")
        print(f"   {'─'*40}")
        # Print content with line wrapping
        for line in doc_content.split('. '):
            if line.strip():
                print(f"   • {line.strip()}.")
        print(f"   {'─'*40}")

        # Embedding info (if available)
        if embeddings:
            print(f"\n🔢 EMBEDDING INFO:")
            print(f"   Vector dimension: {len(embeddings[i])}")
            print(f"   First 5 values: {embeddings[i][:5]}")
            print(f"   Vector type: {type(embeddings[i])}")

    print(f"\n{'='*80}")
    print(f"Total chunks displayed: {len(ids)}")
    print(f"{'='*80}")

def export_chunks_to_json(chunks_data: Dict[str, List[Any]], filename: str = "chromadb_chunks_export.json"):
    """
    Export chunks data to JSON file.
    """
    if not chunks_data:
        print("No data to export.")
        return

    export_data = []

    for i, (chunk_id, doc_content, metadata) in enumerate(zip(
        chunks_data.get('ids', []),
        chunks_data.get('documents', []),
        chunks_data.get('metadatas', [])
    )):
        chunk_info = {
            "chunk_number": i + 1,
            "id": chunk_id,
            "content": doc_content,
            "metadata": metadata,
            "content_length": len(doc_content),
            "word_count": len(doc_content.split())
        }

        # Add embedding info if available
        if chunks_data.get('embeddings'):
            chunk_info["embedding_dimension"] = len(chunks_data['embeddings'][i])
            chunk_info["embedding_sample"] = chunks_data['embeddings'][i][:5].tolist() if hasattr(chunks_data['embeddings'][i], 'tolist') else chunks_data['embeddings'][i][:5]

        export_data.append(chunk_info)

    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Data exported to: {filename}")
        print(f"  Total chunks exported: {len(export_data)}")
    except Exception as e:
        print(f"✗ Error exporting to JSON: {e}")

def create_summary_table(chunks_data: Dict[str, List[Any]]):
    """
    Create a summary table of all chunks.
    """
    if not chunks_data:
        return

    summary_data = []

    for i, (chunk_id, doc_content, metadata) in enumerate(zip(
        chunks_data.get('ids', []),
        chunks_data.get('documents', []),
        chunks_data.get('metadatas', [])
    )):
        summary_data.append({
            "#": i + 1,
            "ID": chunk_id,
            "Label": metadata.get('label', 'N/A'),
            "Chunk ID": metadata.get('chunk_id', 'N/A'),
            "Total Chunks": metadata.get('total_chunks', 'N/A'),
            "Doc Index": metadata.get('doc_index', 'N/A'),
            "Content Length": len(doc_content),
            "Word Count": len(doc_content.split()),
            "Content Preview": doc_content[:50] + "..." if len(doc_content) > 50 else doc_content
        })

    print(f"\n{'='*100}")
    print("SUMMARY TABLE")
    print(f"{'='*100}")
    print(tabulate(summary_data, headers="keys", tablefmt="grid", maxcolwidths=[5, 15, 10, 8, 8, 8, 12, 10, 30]))

def main():
    """
    Main function to run the ChromaDB inspection.
    """
    print("🔍 CHROMADB INSPECTOR")
    print("="*60)

    # Connect to ChromaDB
    try:
        client, collection = setup_chromadb_for_inspection(CHROMA_DB_PATH, COLLECTION_NAME)
    except Exception as e:
        print(f"Failed to connect to ChromaDB. Please check the path and collection name.")
        print(f"Error: {e}")
        return

    # Get first 5 chunks
    chunks_data = get_first_n_chunks(collection, n=5, include_embeddings=False)

    if chunks_data:
        # Display detailed information
        display_chunks_data(chunks_data)

        # Create summary table
        create_summary_table(chunks_data)

        # Export to JSON
        export_chunks_to_json(chunks_data, "./Test/first_5_chunks.json")

        # Additional collection statistics
        print(f"\n📊 COLLECTION STATISTICS:")
        print(f"   Total chunks in collection: {collection.count()}")

        # Get a sample of document indices to understand the range
        try:
            # Get more chunks to see the range
            sample_results = collection.get(limit=20)
            doc_indices = [meta.get('doc_index', 'N/A') for meta in sample_results['metadatas']]
            unique_labels = set(meta.get('label', 'N/A') for meta in sample_results['metadatas'])

            print(f"   Sample document indices range: {min(doc_indices) if doc_indices else 'N/A'} to {max(doc_indices) if doc_indices else 'N/A'}")
            print(f"   Unique labels in sample: {len(unique_labels)}")
            print(f"   Sample labels: {', '.join(list(unique_labels)[:5])}" + ("..." if len(unique_labels) > 5 else ""))

        except Exception as e:
            print(f"   Could not get additional statistics: {e}")

    print(f"\n{'='*60}")
    print("Inspection complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
