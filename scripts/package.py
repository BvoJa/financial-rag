"""Package original project sources for upload as a private Kaggle Dataset."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
destination = root / "dist" / "financebench-local-rag.zip"
destination.parent.mkdir(exist_ok=True)
files = [root / "pyproject.toml", root / "requirements.txt", root / "README.md"]
for directory in ("src", "scripts", "tests", "notebooks", "docs"):
    files.extend(p for p in (root / directory).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, Path("financebench-local-rag") / path.relative_to(root))
print(destination)
