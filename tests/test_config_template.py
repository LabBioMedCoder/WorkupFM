from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from workupflow.config import load_dataset_config
from workupflow.data import prepare_data


class ConfigTemplateTest(unittest.TestCase):
    def test_custom_dataset_config_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "datasets").mkdir()
            shutil.copyfile(Path("configs/template.yaml"), root / "configs/my_dataset.yaml")
            frame = pd.DataFrame(
                {
                    "age": [20, 30, 40, 50, 60],
                    "sex": [0, 1, 0, 1, 0],
                    "outcome": [0, 1, 0, 1, 0],
                    "lab_value_1": [1.0, 2.0, None, 4.0, 5.0],
                    "lab_value_2": [10.0, None, 30.0, 40.0, 50.0],
                    "binary_flag_1": [0, 1, None, 1, 0],
                }
            )
            frame.to_csv(root / "datasets/my_dataset.csv", index=False)

            cfg = load_dataset_config("my_dataset", root=root)
            self.assertEqual(cfg.name, "my_dataset")
            self.assertEqual(cfg.label_col, "outcome")
            self.assertIn("lab_value_1", cfg.spec.target_num)

            _, _, splits = prepare_data("my_dataset", root=root, seed=7)
            self.assertGreater(len(splits["train"].frame), 0)


if __name__ == "__main__":
    unittest.main()
