import shutil
from pathlib import Path

Path("site").mkdir(exist_ok=True)
shutil.copy("jobs.json", "site/jobs.json")
print("Copied jobs.json to site/jobs.json")