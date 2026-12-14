from config import CHROMADB_MAP, DATA_MAP

from .dependencies import *
from .data_preprocess import build_clean_corpus

__all__ = ['create_chromadb_labeled', 'get_entity_chunks']

device = 'cuda' if torch.cuda.is_available(
) else 'mps' if torch.backends.mps.is_available() else 'cpu'
checkpoint_file = '/chroma_progress.json'


def create_chromadb_labeled(dataset: str):
    global checkpoint_file, device
    checkpoint_file = CHROMADB_MAP['chromadb_path'](
        dataset) + '/chroma_progress.json'

    if load_progress_from_json(checkpoint_file).get('status',
                                                    False) == 'completed':
        cprint(
            f"ChromaDB for dataset '{dataset}' already created and marked as completed.\nPath: {CHROMADB_MAP['chromadb_path'](dataset)}\n",
            'light_green')
        return

    cprint(f"\nCreating ChromaDB for dataset: {dataset}", 'cyan')

    # Hardware acceleration configuration
    cprint(f"Using device: {device}", 'cyan')
    if device == 'cuda':
        torch.cuda.empty_cache()
    elif device == 'mps':
        try:
            torch.mps.empty_cache()
        except Exception:
            pass

    data = load_data(dataset=dataset)

    # Setup ChromaDB with GPU
    client, collection = setup_chromadb(dataset=dataset)

    # Generate chunks
    cprint("Generating chunks from documents...", 'cyan')
    documents, metadatas, ids = prepare_chunks_with_overlap(data)

    # Quick preview
    cprint(f"Chunking complete:", 'light_green')
    cprint(f"   Total documents: {len(data):,}", 'light_green')
    cprint(f"   Total chunks generated: {len(documents):,}", 'light_green')
    cprint(f"   Average chunks per document: {len(documents)/len(data):.2f}",
           'light_green')

    # Add documents with GPU optimization
    cprint("\n" + "=" * 50)
    cprint("Starting document ingestion...", 'cyan')
    cprint("=" * 50)

    doc_count = add_documents_with_gpu_optimization(collection=collection,
                                                    documents=documents,
                                                    metadatas=metadatas,
                                                    ids=ids)
    cprint(f"\nFinal result: {doc_count:,} documents in ChromaDB collection",
           'light_green')


# Part 2: Load JSON data with error handling
def load_data(dataset, trying=True):
    """Load JSON data from file with proper error handling."""
    file_path = CHROMADB_MAP['data_file'](dataset)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not data:
            raise ValueError("JSON file is empty")

        assert len(data) > 0, f"Loaded 0 entries from {file_path}"
        cprint(f"Loaded {len(data)} entries from {file_path}", 'light_green')
        return data

    except FileNotFoundError:
        if trying and dataset in DATA_MAP.keys():
            cprint(f"File not found: {file_path}", 'yellow')
            cprint(f"Building clean corpus for {dataset}...", 'yellow')
            build_clean_corpus(dataset=dataset)
            return load_data(dataset, trying=False)

        raise FileNotFoundError(f"Error: File '{file_path}' not found!")

    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(
            f"Error: Invalid JSON format in '{file_path}': {e}",
            doc=f.read(),
            pos=0)
    except Exception as e:
        raise Exception(f"Unexpected error loading data: {e}")


# Part 3: Initialize ChromaDB with GPU optimization
def setup_chromadb(dataset: str):
    """Create persistent ChromaDB client and collection with GPU optimization."""
    client = chromadb.PersistentClient(
        path=CHROMADB_MAP['chromadb_path'](dataset))
    cprint(
        f"ChromaDB persistent client created at: {CHROMADB_MAP['chromadb_path'](dataset)}",
        'light_green')

    # GPU-optimized embedding function
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=CHROMADB_MAP['embedding_model'],
        device=device,  # Use GPU if available
        normalize_embeddings=True  # Better for similarity search
    )
    cprint(
        f"Embedding function loaded: {CHROMADB_MAP['embedding_model']} (on {device.upper()})",
        'light_green')

    try:
        collection = client.get_collection(
            name=CHROMADB_MAP['collection_name'])
        cprint(
            f"Using existing collection '{CHROMADB_MAP['collection_name']}'",
            'cyan')
    except Exception:
        collection = client.create_collection(
            name=CHROMADB_MAP['collection_name'],
            embedding_function=embedding_function,
            metadata={
                "description": "RAG with labeled chunks",
                "device": device
            })
        cprint(f"Created new collection '{CHROMADB_MAP['collection_name']}'",
               'cyan')

    cprint(f"  Current document count: {collection.count()}", 'cyan')
    return client, collection


# Part 4: Chunking function optimized for large datasets
def prepare_chunks_with_overlap(data):
    """Generate chunks with overlap - optimized for speed."""
    if CHROMADB_MAP['overlap_words'] >= CHROMADB_MAP['max_tokens'] / 1.3:
        raise ValueError(
            f"CHROMADB_MAP['overlap_words'] ({CHROMADB_MAP['overlap_words']}) must be less than chunk size (~{int(CHROMADB_MAP['max_tokens']/1.3)} words)"
        )

    documents = []
    metadatas = []
    ids = []

    cprint(
        f"Chunking documents (max {CHROMADB_MAP['max_tokens']} tokens, {CHROMADB_MAP['overlap_words']} word overlap)...",
        'cyan')

    doc_index = 0
    chunk_size_words = int(CHROMADB_MAP['max_tokens'] / 1.3)

    for val in tqdm(data, desc="Chunking", leave=False):
        key, content = next(iter(val.items()))
        label = key.lower()
        words = content.split()
        estimated_tokens = len(words) * 1.3

        if estimated_tokens <= CHROMADB_MAP['max_tokens']:
            documents.append(content)
            metadatas.append({
                "label": label,
                "chunk_id": 0,
                "total_chunks": 1,
                "doc_index": doc_index,
                "original_key": key
            })
            ids.append(f"doc_{doc_index}_chunk_0")
        else:
            total_words = len(words)
            step_size = chunk_size_words - CHROMADB_MAP['overlap_words']
            chunk_id = 0
            chunks = []

            for i in range(0, total_words, step_size):
                if i >= total_words:
                    break

                end_idx = min(i + chunk_size_words, total_words)
                chunk_text = " ".join(words[i:end_idx])
                chunks.append(chunk_text)

                if end_idx >= total_words:
                    break

            total_chunks = len(chunks)
            for chunk_id, chunk_text in enumerate(chunks):
                documents.append(chunk_text)
                metadatas.append({
                    "label": label,
                    "chunk_id": chunk_id,
                    "total_chunks": total_chunks,
                    "doc_index": doc_index,
                    "original_key": key
                })
                ids.append(f"doc_{doc_index}_chunk_{chunk_id}")
                chunk_id += 1

        doc_index += 1

    cprint(f"Created {len(documents):,} chunks from {len(data):,} entries",
           'light_green')
    return documents, metadatas, ids


# Part 5: Progress management with JSON file
def save_progress_to_json(last_index: int,
                          total_chunks: int,
                          collection_count: int,
                          filename: str = checkpoint_file):
    """Save progress information to JSON file."""
    progress_data = {
        "last_processed_index": last_index,
        "total_chunks": total_chunks,
        "collection_count": collection_count,
        "timestamp": datetime.now().isoformat(),
        "status":
        "in_progress" if last_index < total_chunks - 1 else "completed"
    }
    try:
        dir_path = os.path.dirname(filename)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, indent=2)

        return progress_data

    except Exception as e:
        cprint(f"⚠ Error saving progress file: {e}", 'yellow')
        return progress_data


def load_progress_from_json(filename: str = checkpoint_file):
    """Load progress information from JSON file."""
    if not os.path.exists(filename):
        return {}

    try:
        with open(filename, 'r', encoding='utf-8') as f:
            progress_data = json.load(f)

        # Validate the data
        if all(key in progress_data for key in [
                "last_processed_index", "total_chunks", "collection_count",
                "status"
        ]):
            return progress_data
        else:
            cprint("⚠ Invalid progress file format", 'red')
            return {}
    except Exception as e:
        cprint(f"⚠ Error loading progress file: {e}", 'red')
        return {}


def find_start_index_from_chromadb(collection, all_ids):
    """Find the starting index by checking what's already in ChromaDB."""
    cprint("\nAnalyzing ChromaDB collection...", 'cyan')

    collection_count = collection.count()
    cprint(f"  Collection has {collection_count} documents", 'cyan')

    if collection_count == 0:
        cprint("  Starting from beginning (empty collection)", 'cyan')
        return 0, set()

    # Load progress from JSON if available
    progress_data = load_progress_from_json()
    if progress_data:
        last_index = progress_data["last_processed_index"]
        total_in_file = progress_data["total_chunks"]

        if total_in_file == len(
                all_ids) and progress_data["status"] != "completed":
            cprint(f"  Resuming from JSON checkpoint: index {last_index}",
                   'cyan')
            # Return next index to process
            return min(last_index + 1, len(all_ids)), set()

    # If no JSON or mismatch, scan ChromaDB
    cprint("  Scanning ChromaDB for existing IDs...", 'cyan')

    # Optimized scanning for large collections
    existing_ids = set()
    scan_batch_size = min(
        100000, max(CHROMADB_MAP['embedding_batch_size'] * 10, 10000))

    # Use progressive scanning
    for i in range(0, len(all_ids), scan_batch_size):
        batch_ids = all_ids[i:i + scan_batch_size]
        try:
            # Try to get this batch
            results = collection.get(ids=batch_ids, limit=len(batch_ids))
            if results['ids']:
                existing_ids.update(results['ids'])
        except Exception:
            # Batch get failed, try individual checks for smaller batches
            pass

        if i > 0 and i % (scan_batch_size * 10) == 0:
            cprint(f"    Scanned {i:,}/{len(all_ids):,} IDs", 'cyan')

    cprint(f"  Found {len(existing_ids)} existing IDs in ChromaDB", 'cyan')

    # Find first missing ID
    for i, id_ in enumerate(all_ids):
        if id_ not in existing_ids:
            cprint(f"  First missing ID at index {i}: '{id_}'", 'yellow')
            return i, existing_ids

    cprint("  All IDs already in collection!", 'yellow')
    return len(all_ids), existing_ids


def add_documents_with_gpu_optimization(collection, documents, metadatas, ids):
    """Add documents with GPU optimization and ChromaDB-based progress tracking."""

    cprint("\n" + "=" * 70)
    cprint(
        f"Batch Size: {CHROMADB_MAP['batch_size']:,} | Device: {device.upper()}",
        'cyan')
    cprint("=" * 70)

    total_chunks = len(documents)

    # Determine starting point
    start_index, existing_ids = find_start_index_from_chromadb(collection, ids)

    if start_index >= total_chunks:
        cprint("\nAll documents already added to ChromaDB!", 'light_green')
        cprint(f"   Total in collection: {collection.count()}", 'cyan')

        # Clean up progress file if completed
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

        return collection.count()

    remaining = total_chunks - start_index
    cprint(f"Progress Summary:", 'cyan')
    cprint(f"   Total chunks: {total_chunks:,}", 'cyan')
    cprint(f"   Already in DB: {len(existing_ids):,}", 'cyan')
    cprint(f"   Starting from: {start_index:,}", 'cyan')
    cprint(f"   Remaining: {remaining:,}", 'cyan')
    cprint(
        f"   Estimated batches: {remaining // CHROMADB_MAP['batch_size'] + 1}",
        'cyan')
    cprint("-" * 40)

    # Pre-allocate GPU memory if available
    if device == 'cuda':
        torch.cuda.empty_cache()
        cprint(
            f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB available",
            'cyan')

    # Process with optimized batching
    try:
        # Create progress bar
        pbar = tqdm(total=remaining,
                    desc="Adding to ChromaDB",
                    unit="chunks",
                    dynamic_ncols=True,
                    colour='green',
                    leave=True)

        processed_since_last_save = 0
        save_interval = max(
            1, 100000 // CHROMADB_MAP['batch_size'])  # Save every ~100k chunks

        for batch_start in range(start_index, total_chunks,
                                 CHROMADB_MAP['batch_size']):
            batch_end = min(batch_start + CHROMADB_MAP['batch_size'],
                            total_chunks)

            # Prepare batch
            batch_docs = documents[batch_start:batch_end]
            batch_metas = metadatas[batch_start:batch_end]
            batch_ids = ids[batch_start:batch_end]

            # Filter out IDs that might already exist
            if existing_ids:
                filtered_data = []
                for doc, meta, doc_id in zip(batch_docs, batch_metas,
                                             batch_ids):
                    if doc_id not in existing_ids:
                        filtered_data.append((doc, meta, doc_id))

                if not filtered_data:
                    # All duplicates, skip this batch
                    pbar.update(batch_end - batch_start)
                    continue

                # Unzip filtered data
                filtered_docs, filtered_metas, filtered_ids = zip(
                    *filtered_data)
                batch_docs, batch_metas, batch_ids = list(filtered_docs), list(
                    filtered_metas), list(filtered_ids)

            # Add batch to ChromaDB
            try:
                collection.add(documents=batch_docs,
                               metadatas=batch_metas,
                               ids=batch_ids)

                # Update tracking
                if existing_ids:
                    existing_ids.update(batch_ids)

                processed_since_last_save += len(batch_ids)

                # Save progress to JSON periodically
                if processed_since_last_save >= CHROMADB_MAP[
                        'batch_size'] * save_interval:
                    save_progress_to_json(batch_end - 1, total_chunks,
                                          collection.count())
                    processed_since_last_save = 0

                    # Show progress update
                    cprint(
                        f"\n   💾 Progress saved: {batch_end:,}/{total_chunks:,} "
                        f"({batch_end/total_chunks*100:.1f}%)", 'cyan')
                    if device == 'cuda':
                        cprint(
                            f"   🎮 GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB / "
                            f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB",
                            'cyan')

            except Exception as e:
                # Handle potential batch failures
                if "duplicate" in str(e).lower():
                    cprint(f"\nDuplicates detected, trying smaller batches...",
                           'yellow')
                    # Try adding in smaller chunks
                    small_batch_size = max(1, CHROMADB_MAP['batch_size'] // 10)
                    for small_start in range(0, len(batch_docs),
                                             small_batch_size):
                        small_end = min(small_start + small_batch_size,
                                        len(batch_docs))
                        try:
                            collection.add(
                                documents=batch_docs[small_start:small_end],
                                metadatas=batch_metas[small_start:small_end],
                                ids=batch_ids[small_start:small_end])
                        except Exception as e2:
                            if "duplicate" not in str(e2).lower():
                                raise e2
                else:
                    raise e

            # Update progress bar
            pbar.update(batch_end - batch_start)

            # Periodic status updates
            if batch_end % 100000 < CHROMADB_MAP[
                    'batch_size'] and batch_end > 100000:
                elapsed = pbar.format_dict['elapsed']
                rate = batch_end / elapsed if elapsed > 0 else 0
                cprint(
                    f"\n   Speed: {rate:.1f} chunks/sec | "
                    f"Elapsed: {elapsed:.0f}s | "
                    f"ETA: {(total_chunks - batch_end) / rate:.0f}s if rate constant"
                )

            # Manage GPU memory
            if device == 'cuda' and (batch_start //
                                     CHROMADB_MAP['batch_size']) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()

        pbar.close()

        # Final progress save
        save_progress_to_json(
            total_chunks,  # Use total_chunks as last_processed_index for completion
            total_chunks,
            collection.count())

    except KeyboardInterrupt:
        cprint("\n\nProcess interrupted by user!", 'red')

        # Save current progress
        if 'batch_start' in locals():
            current_index = batch_start
        else:
            current_index = start_index

        save_progress_to_json(current_index, total_chunks, collection.count())

        cprint(f"   Progress saved to {checkpoint_file}", 'cyan')
        cprint(f"   Processed up to index: {current_index:,} (inclusive)",
               'cyan')
        cprint(f"   Collection size: {collection.count():,}", 'cyan')
        cprint("   → Run the script again to resume", 'cyan')

        return collection.count()

    except Exception as e:
        cprint(f"\nError occurred: {e}", 'red')

        # Save progress before crashing
        if 'batch_start' in locals():
            current_index = batch_start
            save_progress_to_json(current_index, total_chunks,
                                  collection.count())
            cprint(f"   Progress saved up to index: {current_index}", 'cyan')

        raise

    # Clean up on successful completion
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)

    final_count = collection.count()

    cprint("\n" + "=" * 70)
    cprint("PROCESS COMPLETED SUCCESSFULLY!", 'light_green')
    cprint("=" * 70)
    cprint(f"   Total chunks processed: {total_chunks:,}", 'cyan')
    cprint(f"   Final collection size: {final_count:,}", 'cyan')
    cprint(f"   Device used: {device.upper()}", 'cyan')

    if total_chunks == final_count or total_chunks == len(
            existing_ids):  # Check if all were already present or newly added
        cprint("All chunks added successfully.", 'light_green')
    else:
        cprint(
            f"Note: {total_chunks - final_count:,} chunks may be duplicates!",
            'yellow')

    cprint("=" * 70)

    return final_count


def get_entity_chunks(
    entities: List[str],
    dataset: str,
    partial_match: bool = False,
):
    """
    Get all chunks for specified entities/titles.
    
    Args:
        entities: List of titles to search for
        partial_match: If True, match titles containing the entity (case-insensitive)
                      If False, match exact titles (case-insensitive)
        chromadb_path: Path to ChromaDB persistence directory
        collection_name: Name of ChromaDB collection
        
    Returns:
        Dictionary with entity as key and list of chunk dictionaries as value.
        Each chunk dict contains: 'id', 'content', 'metadata'
    """

    # Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=CHROMADB_MAP['chromadb_path'](dataset))
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2")

    collection = client.get_collection(name=CHROMADB_MAP['collection_name'],
                                       embedding_function=embedding_function)

    # Get all chunks
    all_data = collection.get()

    # Prepare results structure
    results = {}
    # Search for each entity
    for entity in entities:
        entity_results = []
        entity_lower = entity.lower()
        entity_underlined = entity_lower.replace(' ', '_')

        for i in range(len(all_data['ids'])):
            metadata = all_data['metadatas'][i]
            label = metadata.get('label', '').lower()

            # Check for match
            matches = False
            if partial_match:
                matches = (entity_lower in label) or (entity_underlined
                                                      in label)
            else:
                matches = (entity_lower == label) or (entity_underlined
                                                      == label)

            # If match found, add to results
            if matches:
                chunk_data = {
                    'id': all_data['ids'][i],
                    'content': all_data['documents'][i],
                    'metadata': metadata
                }
                entity_results.append(chunk_data)

        # Only add to results if we found matches
        if entity_results:
            results[entity] = entity_results

    return results
