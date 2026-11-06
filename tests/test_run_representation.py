import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from project import run_representation as run


class DatasetProtocolTests(unittest.TestCase):
    def test_imdb_extension_preserves_encoder_and_training_controls(self):
        original = run.comparison_protocol()
        extended = run.comparison_protocol("imdb")
        self.assertEqual(extended["datasets"], ["imdb"])
        self.assertEqual(extended["model_rows"], 74)
        self.assertEqual(extended["base_protocol_sha256"],
                         run.replay.sha(run.PROTOCOL.with_name("budget_protocol_imdb.json")))
        for key in ("encoder", "budgets", "seeds", "methods", "representations", "controls"):
            self.assertEqual(extended[key], original[key])
        self.assertEqual(run.comparison_protocol(), original)


class VectorAlignmentTests(unittest.TestCase):
    def test_equal_size_cache_with_reordered_rows_is_rejected(self):
        spec = run.replay.read_json(run.PROTOCOL)["encoder"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "data.csv"
            data.write_text("id,text\n", encoding="utf-8")
            (folder / "split.json").write_text("{}", encoding="utf-8")
            item = {"source": folder, "data_path": data}
            manifest = {**spec, "status": "completed", "fine_tuned": False, "new_label_queries": 0,
                        "model_sha256": run.ASSET_SHA256, "data_sha256": run.replay.sha(data),
                        "split_sha256": run.replay.sha(folder / "split.json"), "partitions": {},
                        "exporter_sha256": run.replay.sha(run.PROTOCOL.with_name("encode_minilm.py"))}
            for name in ("train", "test"):
                frame = pd.DataFrame({"id": [name + "1", name + "2"], "text": ["a", "b"]})
                item[name] = frame
                file = folder / f"{name}.npy"
                np.save(file, np.eye(2, spec["dimension"], dtype=np.float32))
                manifest["partitions"][name] = {"ids": frame.id.tolist(), "ids_sha256": run.list_hash(frame.id.tolist()),
                    "texts_sha256": run.list_hash(frame.text.tolist()), "file": file.name, "shape": [2, spec["dimension"]],
                    "sha256": run.replay.sha(file)}
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(len(run.load_vectors(folder, item, spec, {})), 2)
            item["train"] = item["train"].iloc[::-1]
            with self.assertRaisesRegex(ValueError, "IDs or cleaned texts"):
                run.load_vectors(folder, item, spec, {})
