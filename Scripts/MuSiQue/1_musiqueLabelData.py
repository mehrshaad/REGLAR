import sys
from pathlib import Path

current_file = Path(__file__).resolve()
webrag_dir = current_file.parent.parent.parent  # Go up 3 levels
sys.path.insert(0, str(webrag_dir))

from config import DATA_MAP


def preprocess_musique_dataset(musique_data_path: str, output_dir: str):
    """
    Complete preprocessing for Musique dataset.
    
    Creates:
    1. documents.jsonl (in 2Wiki format)
    2. questions.json (in question format)
    3. Optionally: train/dev/test splits
    """
    import json
    import os
    from collections import defaultdict

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'Questions'), exist_ok=True)

    # Initialize containers
    all_documents = []
    all_questions = []

    # Track titles for statistics
    title_counts = defaultdict(int)

    # Read and process Musique data
    with open(musique_data_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                node = json.loads(line.strip())
                node_id = node.get('id', f'node_{line_num}')

                # Process documents (paragraphs)
                for para_idx, para in enumerate(node.get('paragraphs', [])):
                    title = para.get('title', '').strip()
                    text = para.get('paragraph_text', '').strip()

                    if not title or not text:
                        continue

                    # Create unique identifier
                    unique_id = f"{node_id}_para{para_idx}"

                    # Clean and create document entry
                    clean_title = title

                    # Create document in 2Wiki format: single key-value pair
                    document_entry = {clean_title: text}

                    all_documents.append(document_entry)
                    title_counts[title] += 1

                # Process question
                if node.get('question'):
                    question_data = {
                        "type": node.get('id', '').split('hop')[0] + 'hop',
                        "question": node.get('question', ''),
                        "answer": node.get('answer', ''),
                        "answerable": node.get('answerable', True),
                        "original_id": node_id,
                        "decomposition": node.get('question_decomposition', [])
                    }
                    all_questions.append(question_data)

            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue

    # Save documents in JSONL format
    documents_path = os.path.join(
        output_dir, f'musique-{DATA_MAP["MuSiQue"]["extentions"][0]}.jsonl')
    with open(documents_path, 'w', encoding='utf-8') as f:
        f.write('[')
        for i, record in enumerate(all_documents):
            sep = ',' if i < len(all_documents) - 1 else ''
            f.write(json.dumps(record, ensure_ascii=False) + sep)
        f.write(']')

    # Save questions in JSON format (filtered to match your example)
    filtered_questions = []
    for q in all_questions:
        # Filter out decomposition info for final output if needed
        filtered_questions.append({
            "type": q["type"],
            "question": q["question"],
            "answer": q["answer"]
        })

    questions_path = os.path.join(output_dir, 'Questions/questions.json')
    with open(questions_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_questions, f, ensure_ascii=False)

    # Print statistics
    print(f"\n📊 Musique Dataset Preprocessing Complete:")
    print(f"   Documents created: {len(all_documents)}")
    print(f"   Questions saved: {len(filtered_questions)}")
    print(f"   Unique titles: {len(title_counts)}")
    print(f"   Most common titles:")
    for title, count in sorted(title_counts.items(),
                               key=lambda x: x[1],
                               reverse=True)[:5]:
        print(f"     - '{title}': {count} occurrences")

    print(f"\n📁 Files saved to {output_dir}:")
    print(f"   - {documents_path}")
    print(f"   - {questions_path}")

    return {"documents": all_documents, "questions": filtered_questions}


preprocess_musique_dataset(musique_data_path=DATA_MAP['MuSiQue']['path'],
                           output_dir='./Data/MuSiQue/')
