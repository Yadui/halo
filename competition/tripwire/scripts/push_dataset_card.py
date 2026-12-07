"""Upload the dataset card and the training-round groups to the (private) HF dataset repo.

    python scripts/push_dataset_card.py   # from competition/tripwire; refuses if the repo is public
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Abhinavy88/tripwire-prompt-injection"
for line in Path(".env").read_text().splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

api = HfApi(token=os.environ["HF_TOKEN"])
if not api.dataset_info(REPO).private:
    raise SystemExit(f"{REPO} is public; refusing to upload")
api.upload_file(path_or_fileobj="cards/tripwire-prompt-injection-dataset.md", path_in_repo="README.md",
                repo_id=REPO, repo_type="dataset", commit_message="Card: red-teaming notice, training rounds")
api.upload_file(path_or_fileobj="data/tripwire/train_r4.jsonl", path_in_repo="train_r4.jsonl", repo_id=REPO,
                repo_type="dataset", commit_message="Add round-4 prompts (second, harder attack per scenario)")
api.upload_folder(folder_path="data/rounds", path_in_repo="rounds", repo_id=REPO,
                  repo_type="dataset", commit_message="Training-round groups (r1, r2, rs3, rs4)")
print("files:", sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")))
