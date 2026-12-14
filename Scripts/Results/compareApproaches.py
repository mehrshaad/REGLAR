import json


def get_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


def save_data(dataset, data):
    with open(f"./Examples/{dataset}.json", 'w') as f:
        json.dump(data, f, indent=2)


def load_jsonl(file_path):
    """Load JSONL file and return list of records"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


dataset = "2WikiMultiHopQA"
llm = "huggingface_gpt-oss-120b"
file_path = {
    "RAG": {
        "fname": f"./Data/{dataset}/Results/rag/{llm}.jsonl",
    },
    "LRAG": {
        "fname": f"./Data/{dataset}/Results/labeled_rag/{llm}.jsonl"
    },
    "LRAG+G": {
        "fname": f"./Data/{dataset}/Results/labeled_rag+graph/{llm}.jsonl"
    },
    "RLRAG": {
        "fname": f"./Data/{dataset}/Results/recursive_labeled_rag/{llm}.jsonl"
    },
    "RLRAG+G": {
        "fname":
        f"./Data/{dataset}/Results/recursive_labeled_rag+graph/{llm}.jsonl"
    }
}

# Load all data
for method in file_path.keys():
    file_path[method]['data'] = load_jsonl(file_path[method]['fname'])

# Build index by question for quick lookup
question_index = {method: {} for method in file_path.keys()}
for method in file_path.keys():
    for record in file_path[method]['data']:
        question = record.get('question')
        if question:
            question_index[method][question] = record

# Find questions where RLRAG+G answered but others returned "Unknown"
comparison_results = []

for record in file_path['RLRAG+G']['data']:
    question = record.get('question')
    rlrag_g_result = record.get('result')

    # Skip if RLRAG+G didn't answer
    if rlrag_g_result.lower() == "unknown":
        continue

    # Check if question exists in all other methods
    comparison = {
        "question": question,
        "answer": record.get('answer'),
        "type": record.get("type"),
        "results": {}
    }

    found_in_all = True
    for method in file_path.keys():
        if method == 'RLRAG+G':
            comparison["results"][method] = {
                "result": rlrag_g_result,
                "correct": rlrag_g_result == record.get('answer'),
                "details": record
            }
        else:
            if question in question_index[method]:
                other_record = question_index[method][question]
                other_result = other_record.get('result')
                comparison["results"][method] = {
                    "result": other_result,
                    "correct": other_result == record.get('answer'),
                    "details": other_record
                }
            else:
                found_in_all = False
                break

    # Only add if question appears in all methods and at least one other returned "Unknown"
    if found_in_all:
        has_unknown = any(comparison["results"][m].get('result') == "Unknown"
                          for m in comparison["results"].keys()
                          if m != 'RLRAG+G')
        if has_unknown:
            comparison_results.append(comparison)

# Save results
save_data(dataset, comparison_results)
print(
    f"Found {len(comparison_results)} questions where RLRAG+G succeeded but others failed"
)
