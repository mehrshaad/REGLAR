import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

current_file = Path(__file__).resolve()
webrag_dir = current_file.parent.parent.parent  # Go up 3 levels
sys.path.insert(0, str(webrag_dir))

from config import DATA_MAP

file_path = f"./Data/HotpotQA/{DATA_MAP['HotpotQA']['name']}-full-dict.json"
output_path = f'./Data/HotpotQA/{DATA_MAP["HotpotQA"]["name"]}-{DATA_MAP["HotpotQA"]["extentions"][0]}.jsonl'


def extract_title_sentences(input_file,
                            output_file,
                            sentences_format='joined'):
    """
    Extract title and sentences from JSONL dataset and create new dataset.
    
    Parameters:
    - input_file: path to your input JSONL file
    - output_file: path to save the new dataset
    - sentences_format: 'joined' (single string) or 'list' (keep as list)
    """

    print("=" * 60)
    print("EXTRACTING TITLE AND SENTENCES")
    print("=" * 60)

    # First pass: count total lines for progress bar
    print("\n📊 Counting records...")
    total_lines = 0
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for _ in f:
                total_lines += 1
        print(f"✓ Found {total_lines:,} records\n")
    except FileNotFoundError:
        print(f"❌ Error: File '{input_file}' not found.")
        return

    # Second pass: extract and transform data
    print("🔄 Processing records...")
    new_dataset = []
    errors = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(
                tqdm(f, total=total_lines, desc="Progress"), 1):
            try:
                record = json.loads(line.strip())

                title = record.get('title', '')
                sentences = record.get('sentences', [])

                # Create new format: {title: sentences}
                if sentences_format == 'joined':
                    # Join all sentences into one string
                    sentences_text = ' '.join(sentences)
                    new_record = {title: sentences_text}
                else:
                    # Keep as list
                    new_record = {title: sentences}

                new_dataset.append(new_record)

            except Exception as e:
                errors += 1
                if errors <= 5:  # Show first 5 errors only
                    print(f"\n⚠️ Error on line {line_num}: {str(e)}")

    # Save the new dataset
    print(f"\n💾 Saving to '{output_file}'...")

    with open(output_file, 'w', encoding='utf-8') as f:
        # Save as JSONL (one record per line)
        f.write('[')
        for i, record in enumerate(new_dataset):
            sep = ',' if i < len(new_dataset) - 1 else ''
            f.write(json.dumps(record, ensure_ascii=False) + sep)
        f.write(']')

    print(f"✅ Complete!")
    print(f"\n📈 SUMMARY:")
    print(f"   - Total records processed: {len(new_dataset):,}")
    print(f"   - Errors encountered: {errors}")
    print(f"   - Output file: {output_file}")
    print(
        f"   - File size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")

    # Show sample
    print(f"\n📋 SAMPLE OUTPUT (first 3 records):")
    print("=" * 60)
    for i, record in enumerate(new_dataset[:3], 1):
        print(f"\nRecord #{i}:")
        for title, sentences in record.items():
            print(f"  Title: {title}")
            print(f"  Sentences: {sentences[:150]}..." if len(str(sentences)) >
                  150 else f"  Sentences: {sentences}")

    return new_dataset


dataset = extract_title_sentences(file_path,
                                  output_path,
                                  sentences_format='joined')


def check_output_file(file_path, num_samples=5):
    """
    Quick check of the output file to verify the transformation worked correctly.
    
    Parameters:
    - file_path: path to your output file
    - num_samples: number of records to display (default: 5)
    """

    print("=" * 60)
    print("OUTPUT FILE CHECKER")
    print("=" * 60)

    try:
        import os
        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
        print(f"\n📁 File: {file_path}")
        print(f"📊 Size: {file_size:.2f} MB\n")

        # Count total records
        print("🔢 Counting records...")
        with open(file_path, 'r', encoding='utf-8') as f:
            total = sum(1 for _ in f)
        print(f"✓ Total records: {total:,}\n")

        # Display samples
        print(f"📋 Showing first {num_samples} records:")
        print("=" * 60)

        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                if i > num_samples:
                    break

                record = json.loads(line.strip())
                for i, rec in enumerate(record, 1):
                    print(f"\n--- Record #{i} ---")
                    for title, sentences in rec.items():
                        print(f"Title: {title}")
                        print(f"Type: {type(sentences).__name__}")

                        # Display sentences (truncate if too long)
                        if isinstance(sentences, str):
                            display = sentences[:200] + "..." if len(
                                sentences) > 200 else sentences
                            print(f"Content: {display}")
                        else:
                            print(
                                f"Content (list with {len(sentences)} items): {sentences}"
                            )
                    if i >= num_samples:
                        break

        print("\n" + "=" * 60)
        print("✅ File looks good!\n")

    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found.")
        print("💡 Make sure you've run the extraction code first!")
    except json.JSONDecodeError as e:
        print(f"❌ JSON Error: {str(e)}")
        print("⚠️ File might be corrupted or in wrong format")
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def delete_input_file(file_path):
    """
    Delete the input file to save space after processing.
    
    Parameters:
    - file_path: path to your input file
    """
    try:
        os.remove(file_path)
        print(f"🗑️ Deleted input file: {file_path}")
    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found.")
    except Exception as e:
        print(f"❌ Error deleting file: {str(e)}")


check_output_file(output_path, num_samples=5)
delete_input_file(file_path)
