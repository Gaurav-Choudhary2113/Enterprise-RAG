import json
from pathlib import Path
from collections import Counter

# 1. Locate our Confluence document directory
docs_dir = Path("data/raw/confluence/documents")

# Get all files recursively inside the directory
all_files = [f for f in docs_dir.rglob("*") if f.is_file()]
print(f"Total files found: {len(all_files)}")

# 2. Check file extensions to see what format we are dealing with
extensions = Counter(f.suffix for f in all_files)
print(f"File extensions: {extensions}")
print(f"Sample filename: {all_files[0].name if all_files else 'No files found'}")

# 3. Load our benchmark questions from questions.jsonl
questions_path = Path("data/questions.jsonl")
with open(questions_path, encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

print(f"Total benchmark questions: {len(questions)}")

# 4. Extract all unique document ID stems from our local files
# (e.g., if a file is 'dsid_123.txt', the stem is 'dsid_123')
local_file_stems = {f.stem for f in all_files}

# 5. Check how many benchmark questions can be fully answered 
# by the documents we currently have on disk
evaluable_questions = []
for q in questions:
    expected_ids = q.get("expected_doc_ids", [])
    # If the question has expected docs and ALL of them exist in our local files
    if expected_ids and all(doc_id in local_file_stems for doc_id in expected_ids):
        evaluable_questions.append(q)

print(f"\nEvaluable questions in this slice: {len(evaluable_questions)} / {len(questions)}")