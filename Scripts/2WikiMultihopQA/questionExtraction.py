import json


def extract_answers_per_question(dataset):
    question_answers = []
    for entry in dataset:
        if "question" in entry and "answer" in entry and 'type' in entry:
            question_answers.append({
                'type': entry["type"],
                'question': entry["question"],
                'answer': entry["answer"]
            })
        else:
            raise 'Not Avaliable'
    return question_answers


# Load dataset from JSON file
with open(r"./Data/2WikiMultihopQA/test.json",
          "r",
          encoding="utf-8") as file:
    dataset = json.load(file)

# Extract answers for each question
question_answers = extract_answers_per_question(dataset)

# Save the extracted answers to a new JSON file
with open("Data/2WikimultihopQA/Questions/questions-test.json",
          "w",
          encoding="utf-8") as file:
    json.dump(question_answers, file, indent=None, ensure_ascii=False)
