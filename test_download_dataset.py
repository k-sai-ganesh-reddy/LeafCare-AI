import tempfile
import unittest
from pathlib import Path

from download_dataset import copy_color_dataset


class CopyColorDatasetTests(unittest.TestCase):
    def test_copies_populated_class_folders_into_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            destination = root / "dataset"
            for class_name in ("Apple___healthy", "Tomato___healthy"):
                image = source / "raw" / "color" / class_name / "sample.JPG"
                image.parent.mkdir(parents=True)
                image.write_bytes(b"image")

            class_count, image_count = copy_color_dataset(source, destination)

            self.assertEqual((class_count, image_count), (2, 2))
            self.assertTrue((destination / "Apple___healthy" / "sample.JPG").is_file())
            self.assertTrue((destination / "Tomato___healthy" / "sample.JPG").is_file())

    def test_rejects_source_without_expected_color_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            with self.assertRaisesRegex(RuntimeError, "Expected PlantVillage color"):
                copy_color_dataset(root / "source", root / "dataset")


if __name__ == "__main__":
    unittest.main()
