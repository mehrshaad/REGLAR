import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

current_file = Path(__file__).resolve()
webrag_dir = current_file.parent.parent.parent  # Go up 3 levels
sys.path.insert(0, str(webrag_dir))

from config import DATA_MAP

file_path = DATA_MAP['HotpotQA']['path']
dicts_output_path = f"./Data/HotpotQA/{DATA_MAP['HotpotQA']['name']}-full-dict.json"
questions_output_path = "./Data/HotpotQA/Questions/questions.json"
join_sentences = False

# Load your HotpotQA dataset
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
except:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
# Prepare output list and a set to track seen documents
converted_data = []
questions = []
title_to_doc = {}  # Maps titles to their document index in converted_data

for item in tqdm(data, desc="Processing documents", dynamic_ncols=True):
    # Store question
    questions.append({
        "type": item["type"],
        "question": item["question"],
        "answer": item["answer"],
        "level": item['level']
    })

    # Get all context titles in this item
    context_titles = [title for title, _ in item["context"]]

    # First pass: create/update all documents
    for title, sentences in item["context"]:
        if title in title_to_doc:
            # Existing document - append new sentences if they're not duplicates
            doc_idx = title_to_doc[title]
            existing_sentences = set(converted_data[doc_idx]["sentences"])
            for sent in sentences:
                if sent not in existing_sentences:
                    if join_sentences:
                        converted_data[doc_idx]["sentences"] += ' ' + sent
                    else:
                        converted_data[doc_idx]["sentences"].append(sent)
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
        new_mentions = set(other_title for other_title in context_titles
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
            f.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
else:
    print(
        f'{dicts_output_path.split("/")[-1]} file already exists. Skipping save.'
    )
print(
    f"✅ Saved {len(converted_data)} unique documents with links to: {output_path}"
)

# Save to file
output_path = Path(questions_output_path)
if not output_path.exists():
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(questions, f, indent=None, ensure_ascii=False)
else:
    print(
        f'{questions_output_path.split("/")[-1]} file already exists. Skipping save.'
    )

print(f"✅ Saved {len(questions)} questions to: {output_path}")
print("Done!")
