import json
import sys
from pathlib import Path

from tqdm import tqdm

current_file = Path(__file__).resolve()
webrag_dir = current_file.parent.parent.parent  # Go up 3 levels
sys.path.insert(0, str(webrag_dir))

from config import DATA_MAP


def clean_mentions(mentions):
    return [{
        'ref_url': m['ref_url'],
        'ref_ids': m['ref_ids']
    } for m in mentions]


input_file = DATA_MAP['2WikiMultihopQA']['path']
output_file = f"./Data/2WikiMultihopQA/{DATA_MAP['2WikiMultihopQA']['name']}-full-dict.json"

# First count total lines for accurate progress barter
print("Counting total records...")
with open(input_file, 'r', encoding='utf-8') as f:
    total_records = sum(1 for _ in f)

print(f"Found {total_records:,} records. Starting processing...")

with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', encoding='utf-8') as outfile:

    for line in tqdm(infile,
                     total=total_records,
                     desc="Processing",
                     unit=" records"):
        item = json.loads(line)
        cleaned_item = {
            'id': item['id'],
            'title': item['title'],
            'sentences': item['sentences'],
            'mentions': clean_mentions(item['mentions'])
        }
        outfile.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')

print(
    f"\nProcessing complete! Saved {total_records:,} records to {output_file}")
