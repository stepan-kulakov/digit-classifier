from pathlib import Path
from typing import Any
from sklearn.linear_model import LogisticRegression

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.2
IMAGE_SIDE = 8
SAMPLE_COUNT = 20
MISTAKE_COUNT = 10

CHARTS_DIR = Path(__file__).resolve().parent / "charts"


def build_models() -> dict[str, Any]:
    return {
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "SVM (RBF kernel)": SVC(gamma="scale"),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                "Logistic regression": LogisticRegression(max_iter=1000),
    }


def plot_samples(pixels: np.ndarray, labels: np.ndarray, path: Path) -> None:
    columns = SAMPLE_COUNT // 2
    fig, axes = plt.subplots(2, columns, figsize=(columns * 1.1, 2.8))
    for ax, row, label in zip(axes.ravel(), pixels[:SAMPLE_COUNT], labels[:SAMPLE_COUNT]):
        ax.imshow(row.reshape(IMAGE_SIDE, IMAGE_SIDE), cmap="gray_r")
        ax.set_title(f"{label}")
        ax.axis("off")
    fig.suptitle("Sample images from the dataset (8x8 pixels)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mistakes(pixels: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    wrong = np.flatnonzero(y_true != y_pred)[:MISTAKE_COUNT]
    if len(wrong) == 0:
        return
    columns = min(len(wrong), 5)
    rows = int(np.ceil(len(wrong) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.6, rows * 1.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, index in zip(axes.ravel(), wrong):
        ax.imshow(pixels[index].reshape(IMAGE_SIDE, IMAGE_SIDE), cmap="gray_r")
        ax.set_title(f"true {y_true[index]}\npred {y_pred[index]}", fontsize=9)
    fig.suptitle("Mistakes of the best model")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    digits = load_digits(return_X_y=True)
    pixels = np.asarray(digits[0])
    labels = np.asarray(digits[1])
    print(f"Dataset: {len(pixels)} images, {IMAGE_SIDE}x{IMAGE_SIDE} pixels, 10 classes")

    x_train, x_test, y_train, y_test = train_test_split(
        pixels, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    x_train, x_test = np.asarray(x_train), np.asarray(x_test)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    print(f"Training images: {len(x_train)}, test images: {len(x_test)}")
    print()

    best_name = ""
    best_accuracy = -1.0
    best_predictions = np.array([])
    print("Model accuracy on the test set")
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        predictions = np.asarray(model.predict(x_test))
        accuracy = float(accuracy_score(y_test, predictions))
        print(f"  {name:<20} {accuracy:.3f}")
        if accuracy > best_accuracy:
            best_name, best_accuracy, best_predictions = name, accuracy, predictions

    print()
    print(f"Best model: {best_name} ({best_accuracy:.3f})")
    print()
    print(classification_report(y_test, best_predictions, digits=3))

    CHARTS_DIR.mkdir(exist_ok=True)
    plot_samples(pixels, labels, CHARTS_DIR / "samples.png")
    plot_confusion_matrix(
        y_test, best_predictions, f"Confusion matrix: {best_name}",
        CHARTS_DIR / "confusion_matrix.png",
    )
    plot_mistakes(x_test, y_test, best_predictions, CHARTS_DIR / "mistakes.png")
    print(f"Charts saved to {CHARTS_DIR}")


if __name__ == "__main__":
    main()