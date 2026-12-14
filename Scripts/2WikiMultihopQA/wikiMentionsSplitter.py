import json
from tqdm.auto import tqdm

import ijson
from tqdm import tqdm

# Full
input_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.jsonl"
input_file = r"./Data/2WikiMultihopQA/para_with_hyperlink.json"
links_file = r".\Data\2WikiMultihopQA\wiki_data-full-link.json"
remaining_file = r".\Data\2WikiMultihopQA\wiki_data-full-textasd.json"

# Demo
input_file = r".\Data\2WikiMultihopQA\wiki_data-demo.json"
links_file = r".\Data\2WikiMultihopQA\wiki_data-demo-link.json"
remaining_file = r".\Data\2WikiMultihopQA\wiki_data-demo-text.json"

with open(input_file, "r", encoding="utf-8") as f:
    parser = ijson.items(f, "item")

    with open(
            links_file, "w", encoding="utf-8"
    ) as link_f:  #, open(remaining_file, "w", encoding="utf-8") as remain_f:
        link_f.write("[\n")  # Start JSON object
        # remain_f.write("[\n")  # Start JSON array
        first = True
        print(f"Done reading file {input_file}")
        for article in tqdm(parser, desc="Processing", dynamic_ncols=True):
            article_id = article["id"]
            mentions = article.get("mentions", [])
            linked_entities = [
                mention["ref_ids"][0] for mention in mentions
                if mention["ref_ids"]
            ]

            if not first:
                link_f.write(",\n")
                # remain_f.write(",\n")

            json.dump({article_id: linked_entities},
                      link_f,
                      ensure_ascii=False)
            # json.dump(
            #     {
            #         "id": article["id"],
            #         "title": article["title"],
            #         "sentences": article["sentences"]
            #     },
            #     remain_f,
            #     ensure_ascii=False,
            # )

            first = False

        link_f.write("\n]")  # Close JSON array
        # remain_f.write("\n]")  # Close JSON array

print(f"Links data saved to {links_file}.")
print(f"Remaining data saved to {remaining_file}.")
