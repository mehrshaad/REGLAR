import ijson
import json

input_file = "Data\HotpotQA\hotpot_train_v1.1.jsonl"
output_file = "Data\HotpotQA\hotpot-demo.jsonl"

demo_items = []

with open(input_file, "rb") as f:
    items = ijson.items(f, "item")
    for _ in range(10):
        demo_items.append(next(items))

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(demo_items, f, ensure_ascii=False, indent=2)

print("Saved first 10 items to demo_hotpot.jsonl")
