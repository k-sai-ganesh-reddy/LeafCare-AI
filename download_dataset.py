import argparse
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPOSITORY_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_files(folder: Path) -> list[Path]:
    return [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def copy_color_dataset(source: Path, destination: Path) -> tuple[int, int]:
    color_dir = source / "raw" / "color"
    if not color_dir.is_dir():
        raise RuntimeError(f"Expected PlantVillage color images under: {color_dir}")

    classes = []
    for folder in color_dir.iterdir():
        if folder.is_dir():
            image_count = len(image_files(folder))
            if image_count:
                classes.append((folder, image_count))
    if len(classes) < 2:
        raise RuntimeError(
            f"Expected at least two class folders with images under: {color_dir}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    for folder, _ in classes:
        shutil.copytree(folder, destination / folder.name, dirs_exist_ok=True)

    image_count = sum(count for _, count in classes)
    if image_count == 0:
        raise RuntimeError(f"No supported images were copied to: {destination}")

    return len(classes), image_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PlantVillage color images into the project's dataset folder."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Use an existing PlantVillage repository instead of cloning it.",
    )
    args = parser.parse_args()

    source = args.source_dir.resolve() if args.source_dir else ROOT / "plantvillage-source"
    if not source.exists():
        if shutil.which("git") is None:
            raise RuntimeError("Git is required to download PlantVillage.")
        subprocess.run(
            ["git", "clone", "--depth", "1", REPOSITORY_URL, str(source)],
            check=True,
        )

    class_count, image_count = copy_color_dataset(source, ROOT / "dataset")
    print(
        f"Dataset ready: {image_count} images across {class_count} classes "
        f"in {ROOT / 'dataset'}"
    )


if __name__ == "__main__":
    main()
