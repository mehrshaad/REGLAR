import json
from typing import Any, Dict, Iterable, List, Iterator, Tuple


def load_json_generic_streaming(path: str) -> Iterator[Dict[str, Any]]:
    """Stream records from file as JSON array/object or JSON Lines. Yields records one by one."""
    # Try as full JSON first
    with open(path, "r", encoding="utf-8") as f:
        try:
            parsed = json.load(f)
            if isinstance(parsed, list):
                for record in parsed:
                    yield record
                return
            if isinstance(parsed, dict):
                # if top-level is dict with items, try to yield values
                vals = list(parsed.values())
                if vals and isinstance(vals[0], dict):
                    for record in vals:
                        yield record
                    return
                yield parsed
                return
        except json.JSONDecodeError:
            # JSON parsing failed, continue to JSON Lines
            pass
        except MemoryError:
            # Memory error, continue to JSON Lines
            pass

    # If we get here, try JSON Lines (memory-efficient)
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # skip bad lines
                continue


def load_json_generic_chunked(path: str,
                              chunk_size: int = 1000
                              ) -> Iterator[List[Dict[str, Any]]]:
    """Load large JSON files in chunks to avoid memory issues."""
    chunk = []
    records_processed = 0

    for record in load_json_generic_streaming(path):
        chunk.append(record)
        records_processed += 1
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
            print(f"Processed {records_processed} records so far...")

    if chunk:
        yield chunk
        print(f"Processed all {records_processed} records")


def mentions_iter(mentions_field: Any) -> Iterable[str]:
    """Yield textual mention candidates from a mentions field (robust to types)."""
    if mentions_field is None:
        return []
    if isinstance(mentions_field, str):
        return [mentions_field]
    if isinstance(mentions_field, dict):
        # common keys
        for k in ("mention", "text", "title", "name", "ref_url"):
            if k in mentions_field and isinstance(mentions_field[k], str):
                return [mentions_field[k]]
        # if dict is mapping id->mention
        vals = []
        for v in mentions_field.values():
            if isinstance(v, str):
                vals.append(v)
        return vals
    if isinstance(mentions_field, list):
        out = []
        for item in mentions_field:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                # Handle the specific structure: {"ref_url": "Punk_rock", "ref_ids": ["23037"]}
                if "ref_url" in item and isinstance(item["ref_url"], str):
                    out.append(item["ref_url"])
                # Also check other common keys
                else:
                    for k in ("mention", "text", "title", "name"):
                        if k in item and isinstance(item[k], str):
                            out.append(item[k])
                            break
        return out
    return []


def record_matches(record: Dict[str, Any], node: str) -> bool:
    """Return True if node appears in title or mentions of record (case-insensitive substring)."""
    if not node:
        return False
    node_l = node.lower()
    title = record.get("title") or record.get("Title") or ""
    if isinstance(title, str) and node_l in title.lower():
        return True
    # some datasets use 'mentions' or 'entities'
    for key in ("mentions", "entities", "linked_entities"):
        if key in record:
            for m in mentions_iter(record[key]):
                if node_l in m.lower():
                    return True
    # fallback: scan other string fields that might contain the node
    for k, v in record.items():
        if k in ("title", "mentions", "entities", "linked_entities"):
            continue
        if isinstance(v, str) and node_l in v.lower():
            # only consider short fields to avoid false positives (optional)
            if len(v) < 500:
                return True
    return False


def find_nodes_in_file_streaming(
        path: str, nodes: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Find matches for multiple nodes using streaming to avoid memory issues."""
    results = {node: [] for node in nodes}
    records_processed = 0

    for record in load_json_generic_streaming(path):
        records_processed += 1
        for node in nodes:
            if record_matches(record, node):
                results[node].append(record)

    print(f"Finished processing {records_processed} total records")
    return results


def find_nodes_in_file_chunked(
        path: str, nodes: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Find matches for multiple nodes using chunked processing for very large files."""
    results = {node: [] for node in nodes}
    total_records = 0

    for chunk_num, chunk in enumerate(
            load_json_generic_chunked(path, chunk_size=1000), 1):
        print(f"Processing chunk {chunk_num} ({len(chunk)} records)...")
        total_records += len(chunk)

        for record in chunk:
            for node in nodes:
                if record_matches(record, node):
                    results[node].append(record)

    print(
        f"Finished processing {total_records} total records across {chunk_num} chunks"
    )
    return results


def parse_nodes_input(nodes_input: str) -> List[str]:
    """Parse nodes input from string to list."""
    if not nodes_input:
        return []

    # Try to load as JSON array first
    try:
        nodes_list = json.loads(nodes_input)
        if isinstance(nodes_list, list):
            return [str(node) for node in nodes_list]
    except json.JSONDecodeError:
        pass

    # Fallback: split by comma
    nodes = [node.strip() for node in nodes_input.split(",") if node.strip()]
    return nodes


def display_results(results: Dict[str, List[Dict[str, Any]]],
                    show_full: bool = False):
    """Display results for all nodes in an organized way."""
    total_matches = 0

    for node, matches in results.items():
        total_matches += len(matches)
        print(f"\n{'='*80}")
        print(f"RESULTS FOR: '{node}'")
        print(f"{'='*80}")

        if not matches:
            print("No matches found.")
            continue

        print(f"Found {len(matches)} matching record(s):")

        for i, rec in enumerate(matches, 1):
            if show_full:
                print(f"\n--- Record {i} ---")
                print(json.dumps(rec, ensure_ascii=False, indent=2))
            else:
                tid = rec.get("id") or rec.get("qid") or rec.get(
                    "idx") or rec.get("index") or i
                title = rec.get("title") or rec.get("Title") or ""
                mentions = rec.get("mentions") or rec.get(
                    "entities") or rec.get("linked_entities") or ""
                print(f"[{i}] id={tid} title={title}")
                # print a short mentions summary
                if mentions:
                    if isinstance(mentions, (list, dict)):
                        mlist = list(mentions_iter(mentions))
                        print("    mentions:", ", ".join(
                            mlist[:3]))  # Show only first 3 to save space
                    else:
                        print(
                            "    mentions:",
                            str(mentions)[:100] + "..."
                            if len(str(mentions)) > 100 else str(mentions))

    print(f"\n{'='*80}")
    print(f"SUMMARY: Found {total_matches} total matches across all nodes")
    print(f"{'='*80}")


def main():
    # path = "./Data/2WikiMultihopQA/wiki_data-demo.json"
    path = "./Data/2WikiMultihopQA/para_with_hyperlink.jsonl"

    # Define your list of nodes to search for
    nodes_input = "Bermuda Mystery,Mafia!"

    # Alternative: you can also provide nodes as a JSON array string
    # nodes_input = '["The Circle (Wipers album)", "Punk_rock", "Wipers"]'

    show_full = False

    # Parse nodes input
    nodes = parse_nodes_input(nodes_input)

    if not nodes:
        print("No nodes provided. Please specify nodes to search for.")
        return

    print(f"Searching for {len(nodes)} nodes: {', '.join(nodes)}")
    print(f"File: {path}")
    print("Using streaming mode to avoid memory issues...")

    try:
        # First try streaming approach
        results = find_nodes_in_file_streaming(path, nodes)

    except MemoryError as e:
        print(f"Memory error with streaming: {e}")
        print("Trying chunked processing as fallback...")
        results = find_nodes_in_file_chunked(path, nodes)
    except Exception as e:
        print(f"Error: {e}")
        print("Trying chunked processing as fallback...")
        results = find_nodes_in_file_chunked(path, nodes)

    # Display results
    display_results(results, show_full)

    # Optional: Save results to file
    save_to_file = input(
        "\nDo you want to save results to a file? (y/n): ").lower().strip()
    if save_to_file in ('y', 'yes'):
        filename = f"search_results_{len(nodes)}_nodes.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {filename}")


if __name__ == "__main__":
    main()
