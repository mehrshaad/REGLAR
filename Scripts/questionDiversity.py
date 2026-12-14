import json
from collections import Counter


def calculate_type_diversity(json_file_path):
    # Load the JSON file
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    # Check if data is a list of dictionaries
    if not (isinstance(data, list)
            and all(isinstance(item, dict) for item in data)):
        raise ValueError("JSON file should contain a list of dictionaries")

    # Extract all 'type' values
    types = [item.get('type') for item in data]

    # Count occurrences of each type
    type_counts = Counter(types)

    # Calculate diversity metrics
    total_items = len(data)
    num_unique_types = len(type_counts)

    # Calculate proportions
    type_proportions = {k: v / total_items for k, v in type_counts.items()}

    # Calculate Shannon diversity index (if needed)
    shannon_index = -sum(p * math.log(p)
                         for p in type_proportions.values() if p > 0)

    return {
        'type_counts': type_counts,
        'total_items': total_items,
        'num_unique_types': num_unique_types,
        'type_proportions': type_proportions,
        'shannon_diversity_index': shannon_index
    }


# Example usage
if __name__ == "__main__":
    import math
    results = calculate_type_diversity(
        './Data/MuSiQue/Questions/questions.json')

    print(f"Total items: {results['total_items']}")
    print(f"Number of unique types: {results['num_unique_types']}")
    print("\nType counts:")
    for type_name, count in results['type_counts'].items():
        print(
            f"{type_name or 'None'}: {count} ({results['type_proportions'][type_name]:.2%})"
        )
