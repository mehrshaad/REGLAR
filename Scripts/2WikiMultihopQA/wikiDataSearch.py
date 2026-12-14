import json
from tqdm import tqdm

input_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.jsonl"


def search_node(node_title):
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get('title') == node_title:
                return item
    return None


if __name__ == "__main__":
    node_input = "Under Age"
    result = search_node(node_input)

    if result:
        print(json.dumps(result, indent=2))
    else:
        print("Node not found.")
