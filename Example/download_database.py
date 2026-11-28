"""Download the NGA-West2 text export used by the examples (needs `pip install gdown`)."""
from pathlib import Path

import gdown

FOLDER_ID = "1l1d5OZXpR3wE9qZ3Yjtc99nCYDmuLEyz"
out = Path(__file__).resolve().parent / "NGA-West2"
if out.exists():
    print(f"{out} already exists")
else:
    gdown.download_folder(id=FOLDER_ID, output=str(out), quiet=False, use_cookies=False)
