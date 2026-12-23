import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mtdata.forecast.model_store import ModelStore


class TestModelStoreBusinessLogic(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp(prefix="model_store_logic_")
        self.store = ModelStore(root=self._tmpdir, ttl_seconds=1)

    def tearDown(self):
        import shutil

        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_cleanup_expired_skips_locked_model_dir(self):
        self.store.save("m", "d", "p", b"data")
        model_dir = self.store._model_dir("m", "d", "p")
        meta_path = model_dir / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)
        meta["last_used"] = meta["created_at"] - 10
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        with self.store._model_dir_lock(model_dir, blocking=True):
            removed = self.store.cleanup_expired()
            self.assertEqual(removed, 0)
            self.assertTrue(model_dir.exists())

        removed = self.store.cleanup_expired()
        self.assertEqual(removed, 1)
        self.assertFalse(model_dir.exists())

    def test_delete_stages_directory_when_recursive_delete_fails(self):
        handle = self.store.save("m", "d", "p", b"data")
        model_dir = self.store._model_dir("m", "d", "p")
        deleted_root = self.store._deleted_root()

        with patch("mtdata.forecast.model_store.shutil.rmtree", side_effect=OSError("disk full")):
            removed = self.store.delete(handle.model_id)

        self.assertTrue(removed)
        self.assertFalse(model_dir.exists())
        staged_dirs = [path for path in deleted_root.iterdir() if path.is_dir()]
        self.assertEqual(len(staged_dirs), 1)
        self.assertEqual(self.store.list_models(), [])

    def test_read_raw_meta_warns_on_corrupt_metadata(self):
        self.store.save("m", "d", "p", b"data")
        model_dir = self.store._model_dir("m", "d", "p")
        (model_dir / "metadata.json").write_text("{corrupt json", encoding="utf-8")

        with self.assertLogs("mtdata.forecast.model_store", level="WARNING") as captured:
            self.assertIsNone(self.store._read_raw_meta(model_dir))
        self.assertTrue(any("metadata.json" in msg for msg in captured.output))
        self.assertEqual(self.store.cleanup_expired(), 0)
        self.assertEqual((model_dir / "model.bin").read_bytes(), b"data")

    def test_read_raw_meta_silent_when_metadata_missing(self):
        model_dir = self.store._model_dir("m", "d", "absent")
        model_dir.mkdir(parents=True, exist_ok=True)
        # No metadata.json present: returns None without emitting a warning.
        self.assertIsNone(self.store._read_raw_meta(model_dir))

    def test_unknown_usage_does_not_imply_expiration(self):
        self.store = ModelStore(root=self._tmpdir, ttl_seconds=3_600)
        self.store.save("keep", "d", "p", b"data")
        for index, value in enumerate([None, "invalid", -1, "NaN", "Infinity", False]):
            name = f"unknown{index}"
            self.store.save(name, "d", "p", b"data")
            meta_path = self.store._model_dir(name, "d", "p") / "metadata.json"
            meta = json.loads(meta_path.read_text())
            meta.update(created_at=1, last_used=value)
            meta_path.write_text(json.dumps(meta))
        self.assertEqual([h.method for h in self.store.list_models(include_expired=True)], ["keep"])
        self.assertEqual(self.store.cleanup_expired(), 0)
        self.assertEqual(self.store.load_bytes("unknown0/d/p"), b"data")

    def test_mark_used_reports_failed_metadata_update(self):
        handle = self.store.save("m", "d", "p", b"data")
        with patch("mtdata.forecast.model_store.atomic_write_text", side_effect=OSError("busy")):
            self.assertFalse(self.store.mark_used(handle.model_id))
        self.assertEqual(self.store.describe_model(handle)["last_used"], handle.created_at)

    def test_legacy_clock_matches_listing_at_ttl_boundary(self):
        handle = self.store.save("m", "d", "p", b"data")
        meta_path = self.store._model_dir("m", "d", "p") / "metadata.json"
        meta = json.loads(meta_path.read_text())
        del meta["last_used"], meta["store_metadata"]
        meta_path.write_text(json.dumps(meta))
        with patch("mtdata.forecast.model_store.time.time", return_value=handle.created_at + 1):
            self.assertFalse(self.store.describe_model(handle)["expired"])
            self.assertEqual(len(self.store.list_models()), 1)
            self.assertEqual(self.store.cleanup_expired(), 0)

    def test_incomplete_model_records_do_not_break_peer_inventory(self):
        self.store.save("good", "d", "p", b"data")
        self.store.save("missing", "d", "p", b"data")
        (self.store._model_dir("missing", "d", "p") / "model.bin").unlink()
        self.store.save("bad", "d", "p", b"data")
        path = self.store._model_dir("bad", "d", "p") / "metadata.json"
        for contents in ["[]", '{"metadata": 42, "created_at": 123}']:
            path.write_text(contents)
            self.assertEqual([h.method for h in self.store.list_models(include_expired=True)], ["good"])


if __name__ == "__main__":
    unittest.main()
