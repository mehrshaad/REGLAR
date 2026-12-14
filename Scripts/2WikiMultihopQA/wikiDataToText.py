import json
from tqdm import tqdm  # For progress bar

input_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.jsonl"
output_file = "./Data/2WikiMultihopQA/wiki_data-full.txt"

# Open the output file in write mode
with open(output_file, 'w', encoding='utf-8') as out_file:
    # Open the input file and process it line by line
    with open(input_file, 'r', encoding='utf-8') as file:
        # Use tqdm to show progress
        for line in tqdm(file, desc="Processing", unit="lines"):
            try:
                data = json.loads(
                    line.strip())  # Parse each line as a JSON object
                filtered_data = {
                    'id':
                    data['id'],
                    'title':
                    data['title'],
                    'sentences':
                    data['sentences'],
                    'mentions': [{
                        'ref_url': m['ref_url'],
                        'ref_id': m['ref_ids']
                    } for m in data['mentions']]
                }

                # Write the filtered data to the output file as a single line
                out_file.write(
                    json.dumps(filtered_data, ensure_ascii=False) + '\n')

            except json.JSONDecodeError as e:
                print(
                    f"Skipping invalid JSON line: {line.strip()}. Error: {e}")

print(f"Successfully processed and saved entries to {output_file}.")
