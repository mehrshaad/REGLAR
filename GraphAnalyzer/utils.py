from config import DATA_MAP, GRAPH_MAP

from .dependencies import *


def preprocess_data_for_graph(dataset: str):
    cprint(f"Preprocessing data for graph of dataset: {dataset}", 'cyan')

    processors = {
        '2WikiMultihopQA': process_wiki_data_from_list,
        'HotpotQA': process_hotpot_from_list,
        'MuSiQue': process_musique_from_list,
    }

    if dataset in processors:
        processors[dataset](dataset=dataset)
    else:
        cprint(f"Dataset {dataset} not supported for graph preprocessing.",
               'red')


def process_wiki_data(dataset: str = '2WikiMultihopQA'):
    try:
        with open(DATA_MAP[dataset]['path'], 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
    except FileNotFoundError:
        raise (f"Data file not found at {DATA_MAP[dataset]['path']}")

    # Process with progress bar
    with open(
            DATA_MAP[dataset]['path'], 'r',
            encoding='utf-8') as infile, open(GRAPH_MAP['edges_path'](dataset),
                                              'w',
                                              encoding='utf-8') as outfile:
        for line in tqdm(infile, total=total_lines, desc="Processing lines"):
            data = json.loads(line)
            title = data['title']

            for mention in data.get('mentions', []):
                edge = {
                    'source': title.lower().strip(),
                    'target': mention['ref_url'].lower().strip(),
                    'relation': 'mentions'
                }
                outfile.write(json.dumps(edge) + '\n')


def process_hotpot_from_list(dataset: str = 'HotpotQA'):
    print(DATA_MAP[dataset]['path'])
    try:

        with open(DATA_MAP[dataset]['path'], 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        total_items = len(data_list)
    except FileNotFoundError:
        raise (f"Data file not found at {DATA_MAP[dataset]['path']}")

    # Ensure output directory exists and process with progress bar
    edges_path = Path(GRAPH_MAP['edges_path'](dataset))
    edges_path.parent.mkdir(parents=True, exist_ok=True)

    with open(edges_path, 'w', encoding='utf-8') as outfile:

        for data in tqdm(data_list, total=total_items,
                         desc="Processing items"):
            title = data['title']

            for mention in data.get('mentions', []):
                edge = {
                    'source': title.lower().strip(),
                    'target': mention['tail'].lower().strip(),
                    'relation': mention.get('relation').lower().strip()
                }
                outfile.write(json.dumps(edge) + '\n')


def process_musique_from_list(dataset: str = 'MuSiQue'):
    print(DATA_MAP[dataset]['path'])
    try:

        with open(DATA_MAP[dataset]['path'], 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        total_items = len(data_list)
    except FileNotFoundError:
        raise (f"Data file not found at {DATA_MAP[dataset]['path']}")

    # Ensure output directory exists and process with progress bar
    edges_path = Path(GRAPH_MAP['edges_path'](dataset))
    edges_path.parent.mkdir(parents=True, exist_ok=True)

    with open(edges_path, 'w', encoding='utf-8') as outfile:

        for data in tqdm(data_list, total=total_items,
                         desc="Processing items"):
            title = data['title']

            for mention in data.get('relations', []):
                edge = {
                    'source': title.lower().strip(),
                    'target': mention['tail'].lower().strip(),
                    'relation': mention.get('relation').lower().strip()
                }
                outfile.write(json.dumps(edge) + '\n')


def process_wiki_data_from_list(dataset: str = '2WikiMultihopQA'):
    print(DATA_MAP[dataset]['path'])
    try:

        with open(DATA_MAP[dataset]['path'], 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        total_items = len(data_list)
    except FileNotFoundError:
        raise (f"Data file not found at {DATA_MAP[dataset]['path']}")

    # Ensure output directory exists and process with progress bar
    edges_path = Path(GRAPH_MAP['edges_path'](dataset))
    edges_path.parent.mkdir(parents=True, exist_ok=True)

    with open(edges_path, 'w', encoding='utf-8') as outfile:

        for data in tqdm(data_list, total=total_items,
                         desc="Processing items"):
            title = data['title']

            for mention in data.get('relations', []):
                edge = {
                    'source': title.lower().strip(),
                    'target': mention['tail'].lower().strip(),
                    'relation': mention.get('relation',
                                            'mentions').lower().strip()
                }
                outfile.write(json.dumps(edge) + '\n')


def process_hotpot(dataset: str = 'HotpotQA'):
    file_path = DATA_MAP[dataset]['path']
    dicts_output_path = DATA_MAP[dataset]['path']

    def create_dict(join_sentences: bool = False):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found at {file_path}")
        except:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = [json.loads(line) for line in f]
        # Prepare output list and a set to track seen documents
        converted_data = []
        title_to_doc = {
        }  # Maps titles to their document index in converted_data

        for item in tqdm(data, desc="Processing documents",
                         dynamic_ncols=True):
            # Store question

            # Get all context titles in this item
            context_titles = [title for title, _ in item["context"]]

            # First pass: create/update all documents
            for title, sentences in item["context"]:
                if title in title_to_doc:
                    # Existing document - append new sentences if they're not duplicates
                    doc_idx = title_to_doc[title]
                    existing_sentences = set(
                        converted_data[doc_idx]["sentences"])
                    for sent in sentences:
                        if sent not in existing_sentences:
                            if join_sentences:
                                converted_data[doc_idx][
                                    "sentences"] += ' ' + sent
                            else:
                                converted_data[doc_idx]["sentences"].append(
                                    sent)
                else:
                    # New document
                    doc = {
                        "title": title,
                        "sentences":
                        ' '.join(sentences) if join_sentences else sentences,
                        "mentions": []
                    }
                    title_to_doc[title] = len(converted_data)
                    converted_data.append(doc)

            # Second pass: update mentions for all documents in this item
            for title in context_titles:
                doc_idx = title_to_doc[title]
                # Add all other titles in this context as mentions (excluding current title)
                new_mentions = set(other_title
                                   for other_title in context_titles
                                   if other_title != title)
                # Merge with existing mentions
                existing_mentions = set(converted_data[doc_idx]["mentions"])
                converted_data[doc_idx]["mentions"] = list(
                    existing_mentions.union(new_mentions))

        # Save to file
        output_path = Path(dicts_output_path)
        if not output_path.exists():
            with output_path.open("w", encoding="utf-8") as f:
                for item in converted_data:
                    cleaned_item = {
                        'title': item['title'],
                        'sentences': item['sentences'],
                        'mentions': item['mentions']
                    }
                    f.write(
                        json.dumps(cleaned_item, ensure_ascii=False) + '\n')
        else:
            print(
                f'{dicts_output_path.split("/")[-1]} file already exists. Skipping save.'
            )
        print(
            f"✅ Saved {len(converted_data)} unique documents with links to: {output_path}"
        )

    create_dict()

    try:
        with open(dicts_output_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
    except FileNotFoundError:
        raise (f"Data file not found at {dicts_output_path}")

    path = Path(GRAPH_MAP['edges_path'](dataset))
    path.parent.mkdir(parents=True, exist_ok=True)

    # Process with progress bar
    with open(dicts_output_path, 'r', encoding='utf-8') as infile, open(
            GRAPH_MAP['edges_path'](dataset), 'w',
            encoding='utf-8') as outfile:
        for line in tqdm(infile, total=total_lines, desc="Processing lines"):
            data = json.loads(line)
            title = data['title']

            for mention in data.get('mentions', []):
                edge = {
                    'source': title,
                    'target': mention,
                    'relation': 'mentions'
                }
                outfile.write(json.dumps(edge) + '\n')
    try:
        os.remove(dicts_output_path)
        cprint(f"Deleted temporary file: {dicts_output_path}", 'light_green')
    except Exception as e:
        cprint(f"Error deleting temporary file: {str(e)}", 'yellow')


def create_graph(dataset: str, force: bool = False):
    if not force and os.path.exists(GRAPH_MAP['graph_path'](dataset)):
        cprint(f"Graph already exists at {GRAPH_MAP['graph_path'](dataset)}",
               'cyan')
        return

    G = nx.Graph()

    # Count total lines first
    try:
        with open(GRAPH_MAP['edges_path'](dataset), 'r',
                  encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
    except FileNotFoundError:
        cprint(f"Edges file not found at {GRAPH_MAP['edges_path'](dataset)}",
               'yellow')
        preprocess_data_for_graph(dataset=dataset)
        with open(GRAPH_MAP['edges_path'](dataset), 'r',
                  encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

    # Load edges with progress bar
    with open(GRAPH_MAP['edges_path'](dataset), 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc="Building graph"):
            edge = json.loads(line)
            G.add_edge(edge['source'],
                       edge['target'],
                       relation=edge.get('relation'))

    # Save the graph
    cprint("Saving graph...", 'cyan')
    with open(GRAPH_MAP['graph_path'](dataset), 'wb') as f:
        pickle.dump(G, f)
    cprint(f"Graph saved to {GRAPH_MAP['graph_path'](dataset)}", 'light_green')

    # Removing the edges file to save storage
    os.remove(GRAPH_MAP['edges_path'](dataset))
    cprint(f"Edges file removed at {GRAPH_MAP['edges_path'](dataset)}",
           'yellow')
