import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from financebench_rag.common import file_hash, fingerprint, restore_index_bundle, write_json


class IndexBundleTests(unittest.TestCase):
    def bundle(self, root, unsafe=False):
        specification = {"chunk_words": 250, "embedding_digest": "test"}
        manifest = {"specification": specification, "chunk_count": 2}
        key = fingerprint(specification)
        files = {f"{key}/complete.json": json.dumps(manifest).encode(),
                 f"{key}/chroma.sqlite3": b"synthetic fixture"}
        if unsafe:
            files[f"{key}/../escape"] = b"bad"
        archive = root / "financebench-index-250.zip"
        with ZipFile(archive, "w") as output:
            for name, value in files.items():
                output.writestr(name, value)
        write_json(root / "index-bundle.json", {
            "fingerprint": key, "manifest": manifest, "archive_sha256": file_hash(archive),
            "file_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()},
        })
        return key

    def test_restores_and_reuses_verified_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = self.bundle(root)
            result = restore_index_bundle(root, root / "indices")
            self.assertEqual(result, root / "indices" / key)
            self.assertEqual((result / "chroma.sqlite3").read_bytes(), b"synthetic fixture")
            self.assertEqual(restore_index_bundle(root, root / "indices"), result)

    def test_rejects_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.bundle(root)
            (root / "financebench-index-250.zip").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                restore_index_bundle(root, root / "indices")

    def test_restores_kaggle_expanded_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = self.bundle(root)
            archive = root / "financebench-index-250.zip"
            with ZipFile(archive) as source:
                source.extractall(root / "financebench-index-250")
            archive.unlink()
            result = restore_index_bundle(root, root / "indices")
            self.assertEqual(result, root / "indices" / key)
            self.assertEqual((result / "chroma.sqlite3").read_bytes(), b"synthetic fixture")

    def test_rejects_traversal_even_with_matching_checksums(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.bundle(root, unsafe=True)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                restore_index_bundle(root, root / "indices")
            self.assertFalse((root / "indices" / "escape").exists())


if __name__ == "__main__":
    unittest.main()
