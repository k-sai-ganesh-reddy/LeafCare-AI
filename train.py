import argparse
import json
import math
import random
from pathlib import Path

import tensorflow as tf # pyright: ignore[reportMissingModuleSource]


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "models"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
MIN_IMAGES_PER_CLASS = 4


def classification_report(
    actual: list[int],
    predicted: list[int],
    *,
    labels: list[int],
    target_names: list[str],
    output_dict: bool = True,
    zero_division: int = 0,
) -> dict[str, dict[str, float] | float]:
    """Build the metrics report without requiring scikit-learn."""
    del output_dict  # This helper always returns the dictionary used by this script.
    report: dict[str, dict[str, float] | float] = {}
    supports: list[int] = []
    scores: list[tuple[float, float, float]] = []

    for label, name in zip(labels, target_names):
        true_positive = sum(
            actual_value == label and predicted_value == label
            for actual_value, predicted_value in zip(actual, predicted)
        )
        support = sum(value == label for value in actual)
        predicted_count = sum(value == label for value in predicted)
        precision = true_positive / predicted_count if predicted_count else zero_division
        recall = true_positive / support if support else zero_division
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else zero_division
        )
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": float(support),
        }
        supports.append(support)
        scores.append((precision, recall, f1))

    total = sum(supports)
    report["accuracy"] = (
        sum(actual_value == predicted_value for actual_value, predicted_value in zip(actual, predicted))
        / total
        if total
        else 0.0
    )
    for name, weighted in (("macro avg", False), ("weighted avg", True)):
        denominator = total if weighted else len(scores)
        averages = [
            sum(score[index] * (supports[i] if weighted else 1) for i, score in enumerate(scores))
            / denominator
            if denominator
            else 0.0
            for index in range(3)
        ]
        report[name] = {
            "precision": averages[0],
            "recall": averages[1],
            "f1-score": averages[2],
            "support": float(total),
        }
    return report


def confusion_matrix(actual: list[int], predicted: list[int], *, labels: list[int]) -> list[list[int]]:
    indices = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for actual_value, predicted_value in zip(actual, predicted):
        if actual_value in indices and predicted_value in indices:
            matrix[indices[actual_value]][indices[predicted_value]] += 1
    return matrix


def collect_dataset(data_dir: Path) -> tuple[list[str], list[int], list[str]]:
    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Provide at least two class folders in {data_dir}")

    image_paths: list[str] = []
    labels: list[int] = []
    classes: list[str] = []

    for label, class_dir in enumerate(class_dirs):
        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"Class '{class_dir.name}' has {len(images)} supported images; "
                f"at least {MIN_IMAGES_PER_CLASS} are required for stratified "
                "train, validation, and test splits."
            )

        classes.append(class_dir.name)
        image_paths.extend(str(path) for path in images)
        labels.extend([label] * len(images))

    return image_paths, labels, classes


def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.decode_image(
        tf.io.read_file(path),
        channels=3,
        expand_animations=False,
    )
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def make_dataset(
    paths: list[str],
    labels: list[int],
    *,
    shuffle: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            len(paths),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )
    return (
        dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


def split_paths(
    paths: list[str],
    *,
    test_size: float,
    random_state: int,
) -> tuple[list[str], list[str]]:
    shuffled = paths.copy()
    random.Random(random_state).shuffle(shuffled)
    holdout_count = math.ceil(len(shuffled) * test_size)
    return shuffled[:-holdout_count], shuffled[-holdout_count:]


def split_dataset(
    paths: list[str],
    labels: list[int],
    number_of_classes: int,
) -> tuple[list[str], list[int], list[str], list[int], list[str], list[int]]:
    train_paths: list[str] = []
    train_labels: list[int] = []
    validation_paths: list[str] = []
    validation_labels: list[int] = []
    test_paths: list[str] = []
    test_labels: list[int] = []

    paths_by_class = {label: [] for label in range(number_of_classes)}
    for path, label in zip(paths, labels):
        paths_by_class[label].append(path)

    for label, class_paths in paths_by_class.items():
        class_train, class_holdout = split_paths(
            class_paths,
            test_size=0.3,
            random_state=RANDOM_SEED + label,
        )
        class_validation, class_test = split_paths(
            class_holdout,
            test_size=0.5,
            random_state=RANDOM_SEED + label,
        )

        train_paths.extend(class_train)
        train_labels.extend([label] * len(class_train))
        validation_paths.extend(class_validation)
        validation_labels.extend([label] * len(class_validation))
        test_paths.extend(class_test)
        test_labels.extend([label] * len(class_test))

    return (
        train_paths,
        train_labels,
        validation_paths,
        validation_labels,
        test_paths,
        test_labels,
    )


def build_model(number_of_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )
    features = base(augment(inputs), training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(number_of_classes, activation="softmax")(features)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--resume", choices=["head", "fine"])
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    paths, labels, classes = collect_dataset(DATA_DIR)
    (
        train_paths,
        train_labels,
        validation_paths,
        validation_labels,
        test_paths,
        test_labels,
    ) = split_dataset(
        paths,
        labels,
        len(classes),
    )

    train_data = make_dataset(train_paths, train_labels, shuffle=True)
    validation_data = make_dataset(validation_paths, validation_labels)
    test_data = make_dataset(test_paths, test_labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_path = OUTPUT_DIR / "classes.json"
    final_path = OUTPUT_DIR / "leafcare.keras"
    if args.evaluate_only or args.resume:
        if json.loads(labels_path.read_text(encoding="utf-8")) != classes:
            raise ValueError("Dataset classes differ from saved model labels")
    else:
        labels_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")

    def callbacks(stage, patience):
        return [
            tf.keras.callbacks.ModelCheckpoint(
                str(OUTPUT_DIR / f"{stage}_latest.keras"), save_best_only=False),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True),
        ]

    if args.evaluate_only:
        model = tf.keras.models.load_model(final_path, compile=False)
    else:
        if args.resume:
            model = tf.keras.models.load_model(OUTPUT_DIR / f"{args.resume}_latest.keras")
            base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model) and layer.name.lower().startswith("efficientnet"))
        else:
            model, base = build_model(len(classes))
        if args.resume != "fine":
            model.fit(train_data, validation_data=validation_data, epochs=15,
                      callbacks=callbacks("head", 3))
            model.save(final_path)
            base.trainable = True
            for layer in base.layers[:-20]:
                layer.trainable = False
            for layer in base.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_data, validation_data=validation_data, epochs=5,
                  callbacks=callbacks("fine", 2))
        model.save(final_path)
        print(f"Model saved before evaluation: {final_path}")

    predictions = model.predict(test_data, verbose=1).argmax(axis=1).tolist()
    evaluation = {
        "report": classification_report(
            test_labels,
            predictions,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            test_labels,
            predictions,
            labels=list(range(len(classes))),
        ),
    }

    (OUTPUT_DIR / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2),
        encoding="utf-8",
    )
    print(f"Saved trained model and evaluation to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
