import os
import json

fname = r'Data/HotpotQA/Results/recursive_labeled_rag+graph/ollama_llama3.3.jsonl'

with open(fname, 'r',encoding='utf-8') as f:
    data = json.load(f)

for index, item in enumerate(data, start=1):
    item['id'] = index

output_path =  fname
with open(output_path, 'w') as f:
    json.dump(data, f,indent=2)
