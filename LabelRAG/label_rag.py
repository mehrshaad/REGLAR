from termcolor import colored

from config import CHROMADB_MAP, DATA_MAP, PRINT_UPDATES

from .chroma_utils import *
from .dependencies import *
from .llm_clients import *
from .llm_utils import *

# The two label-retrieval fixes, individually switchable so their effects can
# be attributed. Both default ON (the shipped behaviour); the full re-run
# showed they help 2Wiki and cost MuSiQue ~0.03 EM together (PAPER_NOTES §21),
# and these let us say which one is responsible rather than reverting blind.
REVERSE_CONTAINMENT = os.environ.get("REGLAR_REVERSE_CONTAINMENT", "1") == "1"
FAIR_SHARE_CROP = os.environ.get("REGLAR_FAIR_SHARE_CROP", "1") == "1"


class LabelRAG:

    # Phase 3 — depth-N / adaptive recursion safety bounds. ENTITY_CAP may
    # be overridden by Phase 2.5's dev-set hyperparameter selection;
    # MAX_ADAPTIVE_ROUNDS is a hard safety ceiling for --depth conv, not a
    # tunable.
    ENTITY_CAP = int(os.environ.get("REGLAR_ENTITY_CAP", 40))
    # Ceiling for --depth conv. It is a safety valve, not a tunable: it should
    # be high enough never to bind, otherwise the "adaptive variant computes
    # the closure fully" claim is false for the questions it truncates.
    MAX_ADAPTIVE_ROUNDS = int(os.environ.get("REGLAR_MAX_ROUNDS", 12))
    # Question entities always survive cap pruning — they anchor the chain.
    QUESTION_ANCHOR_KEEP = 5
    # Label+dense expansion ("recursive_label_dense_rag"): union
    # dense-on-question hits into every round's retrieval instead of using them
    # only as a backfill. NOTE this is label+dense, not the sparse+dense that
    # "hybrid" denotes for the HybridRAG benchmark. Ablated and dropped — no
    # significant effect on any dataset — kept switchable for future work.
    HYBRID_EXPANSION = False
    HYBRID_K = 5
    # D1 frontier expansion: how many candidate bridges a round may keep.
    # 1 reproduces the greedy behaviour (commit to a single bridge, which is
    # unrecoverable when it is wrong); >1 lets the closure carry competing
    # paths and defers disambiguation to the reader, which sees all evidence.
    BRIDGE_CANDIDATES = 3

    def __init__(
        self,
        dataset: str,
        llm_provider: Literal['openai', 'huggingface', 'ollama', 'gemini',
                              'openrouter'],
        llm_model: str = 'default',
        hard_strict: bool = False,
    ):

        self.embedding = create_sbert_mpnet(model="all-MiniLM-L6-v2")
        self.llm_provider = llm_provider
        self.hard_strict = hard_strict
        self.k_min = CHROMADB_MAP['k_min']
        self.k_max = CHROMADB_MAP['k_max']

        if llm_provider.lower() == 'openai':
            self.llm, self.llm_model = create_openai_client(model=llm_model)
        elif llm_provider.lower() == 'huggingface':
            self.llm, self.llm_model = create_huggingface_client(
                model=llm_model)
        elif llm_provider.lower() == 'ollama':
            self.llm, self.llm_model = create_ollama_client(model=llm_model)
        elif llm_provider.lower() == 'gemini':
            self.llm, self.llm_model = create_gemini_client(model=llm_model)
        elif llm_provider.lower() == 'openrouter':
            self.llm, self.llm_model = create_openrouter_client(
                model=llm_model)
        elif llm_provider.lower() == 'claude_cli':
            self.llm, self.llm_model = create_claude_cli_client(
                model=llm_model)
        # Input Paths
        self.dataset = dataset
        chromadb_extension_name = DATA_MAP[dataset]['extentions'][
            0]  # Use the first extension by default
        self.data_chromadb_output = chromadb_extension_name
        self.data_name = f'{DATA_MAP[dataset]["name"]}-{chromadb_extension_name}.jsonl'

        # Paths
        self.persist_directory = f'./Data/{self.dataset}/ChromaDB-{self.data_chromadb_output}'
        self.chroma_collection = None  # Will hold the direct ChromaDB collection
        self.all_metadata_cache = None  # Cache metadata for ultra-fast access
        self.chunk_content_cache = {}  # Cache for chunk content

    def create_chromadb(self):
        create_chromadb_labeled(dataset=self.dataset)

    def load_system_prompt(self):
        filename = f'./Prompts/RAG/prompt_{self.dataset}.txt'
        fallback = f'./Prompts/RAG/prompt.txt'

        try:
            with open(filename, 'r') as file:
                self.system_prompt = file.read()
            cprint(f"Loaded system prompt from {filename}", 'light_green')

        except FileNotFoundError:
            cprint(
                f"{self.dataset} customized RAG prompt file not found at: {filename}\nUsing default prompt...",
                'yellow')
            try:
                with open(fallback, 'r') as file:
                    self.system_prompt = file.read()
            except FileNotFoundError:
                raise (colored(f"Prompt file not found at: {fallback}", 'red'))

    def start(self):
        """Initialize LabelRAG with metadata caching."""
        start_time = time.time()

        # Connect to ChromaDB
        client = chromadb.PersistentClient(path=self.persist_directory)
        embedding_function = SentenceTransformerEmbeddingFunction(
            model_name=CHROMADB_MAP['embedding_model'])
        self.embedding_function = embedding_function

        self.chroma_collection = client.get_collection(
            name='rag', embedding_function=embedding_function)

        # Get all data
        cprint("Loading database metadata...", 'cyan')
        all_data = self.chroma_collection.get(
            include=['metadatas', 'documents'])

        # Initialize caches - USE THESE NAMES
        self.label_to_chunks = {}  # label -> list of chunk info
        self.chunk_content_cache = {}  # chunk_id -> content

        # Build caches
        for i in range(len(all_data['ids'])):
            chunk_id = all_data['ids'][i]
            metadata = all_data['metadatas'][i]
            content = all_data['documents'][i]
            label = metadata.get('label', '').lower()

            # Build label_to_chunks cache
            if label not in self.label_to_chunks:
                self.label_to_chunks[label] = []

            self.label_to_chunks[label].append({
                'id': chunk_id,
                'metadata': metadata,
                'content_length': len(content)
            })

            # Build content cache
            self.chunk_content_cache[chunk_id] = content

        # Load system prompt
        self.load_system_prompt()

        # Status
        total_time = time.time() - start_time
        total_chunks = len(all_data['ids'])
        unique_labels = len(self.label_to_chunks)

        cprint(
            f"ChromaDB loaded: {total_chunks:,} chunks ({unique_labels:,} labels) in {total_time:.1f}s",
            'light_green')

    def run(self,
            question: str,
            entities: List[str],
            k_list: List[int] = None,
            partial_match: bool = True,
            entity_extraction_agent=None,
            depth: Any = 1) -> Dict[str, Any]:
        """
        Run the LabelRAG pipeline.

        `depth` controls recursive entity propagation:
          - 0: no recursion (labeled_rag) — `entities` (the initial
            extraction) is used as-is for retrieval.
          - 1-4: at most that many extraction rounds (fixed depth).
          - "conv": adaptive — loop until the entity set reaches a fixed
            point (no new entities found), hard-capped at
            MAX_ADAPTIVE_ROUNDS rounds. This is the flagship mode.
        """
        if not hasattr(self, 'label_to_chunks') or not hasattr(
                self, 'chunk_content_cache'):
            raise ValueError("LabelRAG not initialized. Call start() first.")

        self.current_question = question

        # RAG baseline: retrieve the top-k DISTINCT documents by embedding
        # similarity to the question, then generate. No labels, no recursion.
        if k_list:
            all_results = []

            for current_k in k_list:
                # Start with empty results for this k
                results = {}

                # Over-fetch, because deduplicating to distinct documents
                # below discards the extra chunks of an already-seen title.
                results = self._get_embedded_chunks(results=results,
                                                    k_needed=current_k * 4)

                # Extract all chunks from results
                all_chunks = []
                for entity, chunks in results.items():
                    for chunk in chunks:
                        all_chunks.append(chunk)

                # If we got chunks, sort by score and keep top current_k
                if all_chunks:
                    all_chunks.sort(key=lambda x: x.get('score', 0),
                                    reverse=True)
                    # k means k distinct DOCUMENTS, matching how every
                    # benchmark retriever (BM25 / BM25+Rerank / Dense /
                    # Hybrid) counts k. Without this, several chunks of one
                    # article consumed the budget and the baseline saw far
                    # fewer sources than its k implied — an unfairness that
                    # favoured our method.
                    top_chunks, seen_titles = [], set()
                    for chunk in all_chunks:
                        title = chunk.get('metadata', {}).get('label', '')
                        if title in seen_titles:
                            continue
                        seen_titles.add(title)
                        top_chunks.append(chunk)
                        if len(top_chunks) == current_k:
                            break

                    # Format into dictionary for context formatting
                    chunks_data = {"similarity_search": top_chunks}

                    # Format context
                    context = self._format_context_from_chunks(chunks_data)

                    # Get LLM answer
                    answer, token_usage = self._get_llm_answer(context=context)

                    # Prepare source documents
                    source_documents = []
                    for chunk in top_chunks:
                        source_documents.append({
                            "chunk_id":
                            chunk['id'],
                            "title":
                            chunk['metadata'].get('label', 'Unknown'),
                            "similarity_score":
                            chunk.get('score', 'N/A'),
                            "content":
                            chunk['content']
                        })

                    result_for_k = {
                        "answer": answer,
                        "k": current_k,
                        "total_chunks_retrieved": len(top_chunks),
                        "source_documents": source_documents,
                        "context_used": context,
                        **token_usage
                    }
                else:
                    result_for_k = {
                        "answer": "Unknown",
                        "k": current_k,
                        "total_chunks_retrieved": 0,
                        "source_documents": [],
                        "context_used": "",
                        **self._get_token_usage()
                    }

                all_results.append(result_for_k)

            return all_results

        self.entity_extraction_agent = entity_extraction_agent

        depth_requested = depth
        depth_reached = 0
        stop_reason = None
        entities_per_round = [list(entities)]

        if depth != 0:
            entities, depth_reached, stop_reason, entities_per_round = (
                self._recursive_entity_closure(
                    initial_entities=entities,
                    partial_match=partial_match,
                    depth=depth))

        if self.hard_strict and (len(entities) == 0
                                 or entities[0].strip() == ''):
            return False

        # Step 1: Retrieve context based on entities (labels). Recursion
        # (if any) is now fully handled above by the explicit depth-N
        # closure — _get_labeled_chunks's own internal single-label
        # auto-expand quirk must not ALSO fire on top of it (it would be
        # an uncounted, unlogged extra LLM call outside this accounting).
        chunks_data = self._get_labeled_chunks(
            entities=entities,
            partial_match=partial_match,
            recursive_entity_extraction=False)

        # Last-resort fallback: if label matching yielded nothing (no
        # entities extracted, or none matched a title), fall back to plain
        # similarity retrieval so the reader still gets a chance. Returning
        # False here scored the question wrong without ever calling the
        # reader — a pipeline artifact, not a model failure.
        total_chunks = sum(len(chunks) for chunks in chunks_data.values())
        if total_chunks == 0:
            chunks_data = self._get_embedded_chunks({}, k_needed=self.k_min)
            total_chunks = sum(len(chunks) for chunks in chunks_data.values())

        if (not chunks_data) or (total_chunks == 0) or (
                list(chunks_data.keys()) == ["similarity_search"]
                and self.hard_strict):
            return False

        # Step 2: Format context for LLM
        context = self._format_context_from_chunks(chunks_data)

        # Step 3: Get LLM answer
        answer, token_usage = self._get_llm_answer(context=context)

        # Step 4: Prepare source documents info
        source_documents = []
        for entity_title, chunks in chunks_data.items():
            for chunk in chunks:
                source_documents.append({
                    "entity":
                    entity_title,
                    "chunk_id":
                    chunk['id'],
                    "title":
                    chunk['metadata'].get('label', 'Unknown'),
                    "chunk_index":
                    chunk['metadata'].get('chunk_id', 'N/A'),
                    "total_chunks":
                    chunk['metadata'].get('total_chunks', 'N/A'),
                    "content":
                    chunk['content']
                })

        result = {
            "answer":
            answer,
            "entities_found":
            list(chunks_data.keys()),
            "total_chunks_retrieved":
            sum(len(chunks) for chunks in chunks_data.values()),
            "source_documents":
            source_documents,
            "context_used":
            context,
            **token_usage
        }

        # Recursion metadata — only meaningful for recursive modes
        # (depth != 0); labeled_rag stays on the plain schema.
        if depth_requested != 0:
            result["depth_requested"] = depth_requested
            result["depth_reached"] = depth_reached
            result["stop_reason"] = stop_reason
            result["entities_per_round"] = entities_per_round

        return result

    def _dedupe_case_insensitive(self, items: List[str]) -> List[str]:
        """Case-insensitive dedupe, preserving first-seen order."""
        seen = set()
        result = []
        for item in items:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result

    def _rank_entities_by_relevance(self, entities: List[str],
                                    keep: int) -> List[str]:
        """Keep the `keep` entities most relevant to the question, always
        retaining the question's own entities first (they anchor the hop
        chain). Falls back to insertion order if embedding fails."""
        if len(entities) <= keep:
            return entities

        anchors = entities[:self.QUESTION_ANCHOR_KEEP]
        candidates = entities[len(anchors):]
        slots = keep - len(anchors)
        if slots <= 0:
            return anchors[:keep]

        try:
            question_embedding = np.asarray(
                self.embedding_function([self.current_question])[0],
                dtype=float)
            candidate_embeddings = np.asarray(
                self.embedding_function(candidates), dtype=float)
            question_norm = np.linalg.norm(question_embedding)
            norms = np.linalg.norm(candidate_embeddings, axis=1)
            denom = norms * question_norm
            scores = np.where(
                denom > 0,
                candidate_embeddings.dot(question_embedding) / np.where(
                    denom > 0, denom, 1.0), 0.0)
            order = np.argsort(-scores)[:slots]
            ranked = [candidates[i] for i in sorted(order)]
        except Exception as e:
            if PRINT_UPDATES:
                cprint(f"Entity ranking failed, keeping insertion order: {e}",
                       'yellow')
            ranked = candidates[:slots]

        return anchors + ranked

    def _recursive_entity_closure(self, initial_entities: List[str],
                                  partial_match: bool, depth: Any):
        """
        Compute the entity closure E* per Phase 3's algorithm: repeatedly
        retrieve labeled chunks for the current entity set, re-extract
        entities from that content, and fold in any genuinely new ones —
        until the set stops growing (a fixed point), a fixed round budget
        is exhausted, or the entity cap is hit.

        `depth`: int (exact number of rounds) or "conv" (adaptive — loop
        to the fixed point, hard-capped at MAX_ADAPTIVE_ROUNDS).

        Returns (E_all, depth_reached, stop_reason, entities_per_round).
        entities_per_round[0] is the initial (round-0) entity set;
        entities_per_round[i] for i>=1 is ONLY the entities newly added in
        round i (not the cumulative set).
        """
        E_all = self._dedupe_case_insensitive(initial_entities)
        entities_per_round = [list(E_all)]

        max_rounds = depth if isinstance(depth, int) else self.MAX_ADAPTIVE_ROUNDS
        depth_reached = 0
        stop_reason = "depth"

        for i in range(1, max_rounds + 1):
            # Extraction-context retrieval — matches the pre-Phase-3
            # one-round recursion exactly at i==1 (same call shape, same
            # ≤3-chunks/entity limit inside _format_contexts_for_extraction).
            e_new_raw = self._get_labeled_chunks(entities=E_all,
                                                 partial_match=partial_match,
                                                 extract_enteties=True)

            existing_lower = {x.lower() for x in E_all}
            e_new = [
                e for e in e_new_raw
                if e.lower() not in existing_lower and e.strip() != ''
            ]
            # D1: keep up to BRIDGE_CANDIDATES candidates for this hop
            # (extraction returns them ranked most-likely-first) instead of
            # committing to one. A wrong single bridge sends every later
            # round down an unrecoverable path.
            e_new = e_new[:self.BRIDGE_CANDIDATES]
            entities_per_round.append(e_new)

            if not e_new:
                stop_reason = "converged"
                depth_reached = i - 1
                break

            E_all = E_all + e_new
            depth_reached = i

            if len(E_all) > self.ENTITY_CAP:
                E_all = self._rank_entities_by_relevance(E_all,
                                                        self.ENTITY_CAP)
                stop_reason = "cap"
                break
        else:
            stop_reason = "depth"

        return E_all, depth_reached, stop_reason, entities_per_round

    def _get_labeled_chunks(
            self,
            entities: List[str],
            partial_match: bool = True,
            flag: bool = True,
            stabilize: bool = True,
            extract_enteties: bool = False,
            recursive_entity_extraction: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """
        Entity search using cached metadata with similarity scoring.
        """
        results = {}

        # An empty/whitespace entity substring-matches EVERY label (''
        # is "in" any string), which pulled the entire corpus and then
        # tripped the size guard in run(). Never let one reach matching.
        entities = [e for e in entities if str(e).strip()]

        for entity in entities:
            entity_lower = entity.lower()
            entity_results = []

            # Handle underscores/spaces by creating normalized versions
            normalized_entity = entity_lower.replace('_', ' ')

            if partial_match:
                # Search through all labels for partial matches
                for label, chunks in self.label_to_chunks.items():
                    # Check both original and normalized versions
                    if (entity_lower in label) or (normalized_entity in label):
                        for chunk_info in chunks:
                            # Get content from cache
                            content = self.chunk_content_cache.get(
                                chunk_info['id'], '')
                            entity_results.append({
                                'id':
                                chunk_info['id'],
                                'content':
                                content,
                                'metadata':
                                chunk_info['metadata'],
                                'score':
                                1.0  # Will be updated with similarity score
                            })
            else:
                # Exact match - check both original and normalized versions
                exact_match_found = False

                # Try exact match with original entity
                if entity_lower in self.label_to_chunks:
                    for chunk_info in self.label_to_chunks[entity_lower]:
                        content = self.chunk_content_cache.get(
                            chunk_info['id'], '')
                        entity_results.append({
                            'id':
                            chunk_info['id'],
                            'content':
                            content,
                            'metadata':
                            chunk_info['metadata'],
                            'score':
                            1.0  # Will be updated with similarity score
                        })
                    exact_match_found = True

                # If no exact match, try with normalized version
                if not exact_match_found and normalized_entity in self.label_to_chunks:
                    exact_match_found = True
                    for chunk_info in self.label_to_chunks[normalized_entity]:
                        content = self.chunk_content_cache.get(
                            chunk_info['id'], '')
                        entity_results.append({
                            'id':
                            chunk_info['id'],
                            'content':
                            content,
                            'metadata':
                            chunk_info['metadata'],
                            'score':
                            1.0  # Will be updated with similarity score
                        })

                # Per-entity partial fallback. Previously the fallback was
                # all-or-nothing (only when NO entity matched), so as soon
                # as one entity matched a title exactly, every other entity
                # needing a partial match was silently dropped. In the
                # closure loop that made the context SHRINK between rounds
                # — anchors disappeared once a newly discovered entity
                # matched exactly — and extraction then found nothing new,
                # which the loop misread as convergence.
                if not exact_match_found:
                    for label, chunks in self.label_to_chunks.items():
                        # Containment is tested BOTH ways. Forward alone
                        # ("entity inside title") misses entities that are
                        # more specific than the title — extracting
                        # "Orhan Gazi" never matched the title "orhan".
                        # Reverse matches are length-guarded so short titles
                        # like "of" cannot match everything.
                        if (entity_lower in label) or (normalized_entity
                                                       in label) or (
                                REVERSE_CONTAINMENT and len(label) >= 4
                                and (label in entity_lower
                                     or label in normalized_entity)):
                            for chunk_info in chunks:
                                entity_results.append({
                                    'id':
                                    chunk_info['id'],
                                    'content':
                                    self.chunk_content_cache.get(
                                        chunk_info['id'], ''),
                                    'metadata':
                                    chunk_info['metadata'],
                                    'score':
                                    1.0
                                })

            if entity_results:
                # Compute similarity scores for label-based chunks
                entity_results = self._compute_similarity_scores(
                    entity_results)
                results[entity] = entity_results

        # Hybrid: union dense-on-question hits into EVERY round, including the
        # context extraction reads. Placed before the extraction early-return
        # on purpose — this is what lets the closure jump a lexical
        # disconnection via dense and then keep expanding by entity from the
        # documents it lands on.
        if self.HYBRID_EXPANSION:
            results = self._get_embedded_chunks(results,
                                                k_needed=self.HYBRID_K)

        if extract_enteties:
            context = self._format_contexts_for_extraction(entities=entities,
                                                           results=results)
            return [
                str(ent).replace('"', '').strip()
                for ent in self.entity_extraction_agent.extract_entities(
                    content=context) if str(ent).strip() != ''
            ]

        # If only 1 label found — auto-expand via a recursive extraction
        # call. Gated on recursive_entity_extraction so non-recursive modes
        # (e.g. labeled_rag) don't silently perform recursion-like behavior.
        if len(results) == 1 and flag and recursive_entity_extraction:
            extracted_entities = self.entity_extraction_agent.extract_entities(
                question=next(iter(results.values()))[0]['content'])
            return self._get_labeled_chunks(
                entities=self._merge_lists(entities, extracted_entities),
                partial_match=False,
                flag=False,
                stabilize=stabilize,
                recursive_entity_extraction=recursive_entity_extraction)

        # If no labels found
        if len(results) == 0 and not partial_match:
            return self._get_labeled_chunks(
                entities=entities,
                partial_match=True,
                flag=True,
                stabilize=stabilize,
                recursive_entity_extraction=recursive_entity_extraction)

        # If not enough chunks -> retrieve by similarity
        total_chunks = sum(len(chunks) for chunks in results.values())
        if total_chunks < self.k_min and stabilize:
            # Use vector similarity search to get more chunks
            results = self._get_embedded_chunks(results)

        # If too many chunks -> crop to k_max by similarity. Generic
        # entities ("Japan", "New York") match hundreds of labels; without
        # this the size guard in run() discarded the question outright.
        total_chunks = sum(len(chunks) for chunks in results.values())
        if total_chunks > self.k_max and stabilize:
            results = self._crop_by_similarity(results, self.k_max)

        return results

    def _compute_similarity_scores(
            self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Compute similarity scores for chunks using the current question.
        
        Args:
            chunks: List of chunks without similarity scores or with placeholder scores
            
        Returns:
            List of chunks with updated similarity scores
        """
        if not chunks:
            return chunks

        try:
            # Fetch stored embeddings by id and cosine them against the
            # question. The previous version filtered on a metadata "id"
            # field that does not exist (metadata carries chunk_id /
            # doc_index / label / original_key / total_chunks), so every
            # chunk kept its 1.0 placeholder and any downstream ranking
            # was really insertion order.
            chunk_ids = [chunk['id'] for chunk in chunks]

            stored = self.chroma_collection.get(ids=chunk_ids,
                                                include=['embeddings'])
            id_to_embedding = {}
            if stored and stored.get('ids'):
                for cid, emb in zip(stored['ids'], stored['embeddings']):
                    id_to_embedding[cid] = np.asarray(emb, dtype=float)

            question_embedding = np.asarray(
                self.embedding_function([self.current_question])[0],
                dtype=float)
            question_norm = np.linalg.norm(question_embedding)

            for chunk in chunks:
                emb = id_to_embedding.get(chunk['id'])
                if emb is None or question_norm == 0:
                    chunk['score'] = 0.0
                    continue
                denom = question_norm * np.linalg.norm(emb)
                chunk['score'] = float(
                    np.dot(question_embedding, emb) / denom) if denom else 0.0

            return chunks

        except Exception as e:
            if PRINT_UPDATES:
                cprint(f"Warning: Could not compute similarity scores: {e}",
                       'yellow')
            # Keep existing scores
            for chunk in chunks:
                chunk['score'] = chunk.get('score', 0.5)
            return chunks

    def _crop_by_similarity(self, results: Dict[str, List[Dict[str, Any]]],
                            k_max: int) -> Dict[str, List[Dict[str, Any]]]:
        """
        Crop results to k_max chunks based on similarity scores.
        
        Args:
            results: Dictionary of entities with their chunks
            k_max: Maximum number of chunks to keep
            
        Returns:
            Cropped results dictionary
        """
        # Round-robin across entities by rank, rather than a global top-k.
        # A generic or fragmentary entity can match hundreds of titles
        # ("Robert" -> 507 chunks); under a global cut it consumed the entire
        # budget and evicted the single correct document contributed by a
        # precise entity ("1st Earl of Gloucester" -> 2 chunks). Fair-share
        # keeps every entity represented, then fills leftover slots by score.
        ranked = {}
        for entity_key, chunks in results.items():
            ranked[entity_key] = sorted(
                [dict(c, entity_key=entity_key) for c in chunks],
                key=lambda x: x.get('score', 0), reverse=True)

        top_chunks, seen = [], set()
        if not FAIR_SHARE_CROP:
            # Diagnostic path only: the original global top-k, kept so the
            # two retrieval fixes can be attributed separately.
            top_chunks = sorted((c for v in ranked.values() for c in v),
                                key=lambda x: x.get('score', 0),
                                reverse=True)[:k_max]
            seen = {c['id'] for c in top_chunks}
        depth = 0
        while len(top_chunks) < k_max and any(
                depth < len(v) for v in ranked.values()):
            for entity_key in ranked:
                if len(top_chunks) >= k_max:
                    break
                if depth < len(ranked[entity_key]):
                    c = ranked[entity_key][depth]
                    if c['id'] not in seen:
                        seen.add(c['id'])
                        top_chunks.append(c)
            depth += 1

        # Any remaining budget goes to the best-scoring leftovers.
        if len(top_chunks) < k_max:
            rest = sorted((c for v in ranked.values() for c in v
                           if c['id'] not in seen),
                          key=lambda x: x.get('score', 0), reverse=True)
            top_chunks.extend(rest[:k_max - len(top_chunks)])

        # Rebuild results dictionary
        new_results = {}
        for chunk in top_chunks:
            entity_key = chunk['entity_key']
            # Remove the entity_key from the chunk before storing
            chunk_copy = chunk.copy()
            del chunk_copy['entity_key']

            if entity_key not in new_results:
                new_results[entity_key] = []
            new_results[entity_key].append(chunk_copy)

        return new_results

    def _get_embedded_chunks(
            self,
            results: Dict[str, List[Dict[str, Any]]],
            k_needed: int = None) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve additional chunks using vector similarity search.
        
        Args:
            results: Current labeled chunks dictionary
            k_needed: Number of chunks needed (if None, uses self.k_min)
            
        Returns:
            Dictionary with added similarity-based chunks
        """
        if k_needed is None:
            # Calculate how many more chunks we need
            total_chunks = sum(len(chunks) for chunks in results.values())
            k_needed = max(0, self.k_min - total_chunks)

        if k_needed <= 0:
            return results

        # Get all existing chunk IDs to avoid duplicates
        existing_ids = set()
        for entity_chunks in results.values():
            for chunk in entity_chunks:
                existing_ids.add(chunk['id'])

        # Use vector similarity search
        try:
            query_results = self.chroma_collection.query(
                query_texts=[self.current_question],
                n_results=k_needed * 2,  # Get extra
                include=['documents', 'metadatas', 'distances'])

            # Process results
            new_chunks = []
            if query_results and query_results['ids'][0]:
                for i in range(len(query_results['ids'][0])):
                    chunk_id = query_results['ids'][0][i]

                    # Skip duplicates
                    if chunk_id in existing_ids:
                        continue

                    # Convert distance to similarity
                    distance = query_results['distances'][0][i]
                    similarity_score = 1.0 - distance

                    # Get content from cache or query results
                    content = self.chunk_content_cache.get(
                        chunk_id, query_results['documents'][0][i])

                    chunk_data = {
                        'id': chunk_id,
                        'content': content,
                        'metadata': query_results['metadatas'][0][i],
                        'score': similarity_score,
                        'source': 'similarity_search'
                    }
                    new_chunks.append(chunk_data)
                    existing_ids.add(chunk_id)

                    if len(new_chunks) >= k_needed:
                        break

            # Add new chunks
            if new_chunks:
                results["similarity_search"] = new_chunks

        except Exception as e:
            cprint(f"Warning: Vector similarity search failed: {e}", 'yellow')

        return results

    def _merge_lists(self,
                     list1: list,
                     list2: list,
                     remove_partially_duplicates: bool = False) -> list:
        if remove_partially_duplicates:
            result = []
            for item2 in list2:
                # Check if item2 is a substring of any item in list1
                found = False
                for item1 in list1:
                    if item2.lower() in item1.lower():
                        # If it's a substring, keep the longer version from list1 (if not already added)
                        if item1 not in result:
                            result.append(item1)
                        found = True
                        break
                if not found:
                    # If no match in list1, just keep item2
                    if item2 not in result:
                        result.append(item2)
        else:
            lower_set = {x.lower() for x in list1}
            result = list1 + [
                item for item in list2 if item.lower() not in lower_set
            ]

        return result

    def _format_context_from_chunks(
            self, chunks_data: Dict[str, List[Dict[str, Any]]]) -> str:
        """
        Format retrieved chunks into a context string for the LLM.
        """
        if not chunks_data:
            return "No relevant context found."

        formatted_parts = []

        for entity_title, chunks in chunks_data.items():
            formatted_parts.append(
                f"=== Documents related to '{entity_title}' ===")

            for i, chunk in enumerate(
                    chunks[:5]):  # Limit to 5 chunks per entity
                metadata = chunk['metadata']
                content = chunk['content']

                chunk_info = f"\n[Document {i+1}"
                if 'label' in metadata:
                    chunk_info += f" - Title: {metadata['label']}"
                chunk_info += "]"

                formatted_parts.append(chunk_info)
                formatted_parts.append(f"Content: {content}")
                formatted_parts.append("")  # Empty line

            formatted_parts.append("")  # Empty line between entities

        return "\n".join(formatted_parts).strip()

    def _format_contexts_for_extraction(
            self, entities: List[str],
            results: Dict[str, List[Dict[str, Any]]]) -> str:
        context_parts = []

        for entity in entities:
            if entity in results and results[entity]:
                # 3 most question-relevant chunks per entity. Insertion
                # order would pick arbitrary articles when an entity
                # partial-matches many labels.
                ranked = sorted(results[entity],
                                key=lambda c: c.get('score', 0.0),
                                reverse=True)
                all_content = []
                for chunk in ranked[:3]:
                    all_content.append(chunk['content'])

                combined_content = "\n".join(all_content)
                context_parts.append(
                    f'Context for entity "{entity}":\n{combined_content}')

        contexts_formatted = "\n\n".join(context_parts)
        return f'{self.current_question}\n\n{contexts_formatted}'

    def _get_llm_answer(self, context: str) -> str:
        """
        Get answer from LLM using your existing LLM setup.
        """
        # Format the prompt with context AND question (prompt.txt has both
        # {context} and {question} placeholders — both must be substituted,
        # or the LLM sees the literal string "{question}" and the question
        # appended twice).
        full_prompt = self.system_prompt.replace(
            "{context}", context).replace("{question}", self.current_question)

        try:
            # Call LLM based on your provider
            if hasattr(self.llm, 'invoke'):
                # LangChain style
                response = self.llm.invoke(full_prompt)
                if hasattr(response, 'content'):
                    output = response.content.strip()
                else:
                    output = str(response).strip()
            else:
                # Direct call
                output = str(self.llm(full_prompt)).strip()
            return output, self._get_token_usage(prompt=full_prompt,
                                                 response=output)
        except Exception as e:
            return f"Error generating answer: {str(e)[:100]}", self._get_token_usage(
            )

    def _get_token_usage(self, prompt: str = 0, response: str = 0) -> dict:
        model = self.llm_model
        model = model.split('/')[-1].lower().strip()
        input_tokens = get_token_count(prompt, model)
        output_tokens = get_token_count(response, model)

        return {
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens
            },
            "cost":
            calculate_llm_cost(pricing=LLM_MAP[self.llm_provider]["models"][
                self.llm_model]["pricing"],
                               input_tokens=input_tokens,
                               output_tokens=output_tokens)
        }
