import json
from tqdm import tqdm

input_file = "C:/Users/arash/OneDrive/Desktop/Projects/WebRAG/WebRAG/Data/2WikiMultihopQA/wiki_data-full.json"
output_file = "C:/Users/arash/OneDrive/Desktop/Projects/WebRAG/WebRAG/Data/2WikiMultihopQA/wiki_data-full1.json"

sentences_list = []

# First, count the number of lines for accurate progress tracking
with open(input_file, 'r', encoding='utf-8') as f_in:
    total_lines = sum(1 for _ in f_in)

# Now process the file with tqdm progress bar
with open(input_file, 'r', encoding='utf-8') as f_in:
    for line in tqdm(f_in, total=total_lines, desc="Processing lines"):
        try:
            data = json.loads(line)
            sentences_list.extend(data["sentences"])
        except json.JSONDecodeError:
            print(f"\nSkipping invalid JSON line: {line.strip()}")

with open(output_file, 'w', encoding='utf-8') as f_out:
    json.dump(sentences_list, f_out, ensure_ascii=False, indent=2)

print(f"\nSaved {len(sentences_list)} sentences to {output_file}")
