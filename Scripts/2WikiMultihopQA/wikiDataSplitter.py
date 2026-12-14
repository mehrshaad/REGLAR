import json
import os

from tqdm import tqdm

input_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.jsonl"
output_file = r"Data\2WikiMultihopQA\wiki_data-full.json"
output_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.json"
max_size_mb = 50


def crop_jsonl(input_file, output_file, max_size_mb):
    max_size_bytes = max_size_mb * 1024 * 1024
    current_size = 0
    data = []

    try:
        with open(input_file, 'r', encoding='utf-8') as infile:
            for line in tqdm(infile, desc="Processing lines", unit="lines", dynamic_ncols=True, total=sum(1 for _ in open(input_file, 'r', encoding='utf-8'))):
                # if current_size >= max_size_bytes:
                #     break
                try:
                    json_obj = json.loads(line.strip())
                    data.append(json_obj)
                    current_size += len(
                        json.dumps(json_obj,
                                   ensure_ascii=False).encode('utf-8')) + 1
                except json.JSONDecodeError as e:
                    print(f"Skipping invalid JSON line: {e}")

        with open(output_file, 'w', encoding='utf-8') as outfile:
            json.dump(data, outfile, ensure_ascii=False, indent=None)

        print(
            f"File successfully cropped to {output_file}. Size: {os.path.getsize(output_file) / (1024 * 1024):.2f} MB"
        )
    except Exception as e:
        print(f"An error occurred: {e}")


crop_jsonl(input_file, output_file, max_size_mb)
