import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_DIR / "dataset" / "PVF-10" / "PVF_10_112x112" / "train"
TEST_DIR = PROJECT_DIR / "dataset" / "PVF-10" / "PVF_10_112x112" / "test"
MODEL_PATH = PROJECT_DIR / "model" / "solar_resnet18_best.pth"
RESULT_PATH = PROJECT_DIR / "model" / "evaluation_results.json"


def normalize_class_name(class_name: str) -> str:
    name = class_name.strip()
    if len(name) >= 2 and name[:2].isdigit():
        name = name[2:]
    return name.strip().lower()


def save_evaluation_results(
    accuracy: float,
    precision: float,
    recall: float,
    f1: float,
    class_names: list[str],
    report: dict,
    cm: list[list[int]],
    test_size: int,
) -> None:
    result_payload = {
        "model": "ResNet-18",
        "checkpoint": MODEL_PATH.name,
        "dataset": "PVF-10",
        "training_images": 5025,
        "test_images": test_size,
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "validation_accuracy": 0.909639,
        "class_names": class_names,
        "classification_report": report,
        "confusion_matrix": cm,
    }

    with RESULT_PATH.open("w", encoding="utf-8") as output_file:
        json.dump(result_payload, output_file, indent=2)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("SolarGuard AI - ResNet-18 Model Evaluation")
    print("=" * 60)
    print(f"Device: {device}")

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training dataset not found:\n{TRAIN_DIR}")
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test dataset not found:\n{TEST_DIR}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found:\n{MODEL_PATH}")

    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
    train_classes = train_dataset.classes
    train_class_to_idx = train_dataset.class_to_idx
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=transform)

    train_normalized_mapping = {
        normalize_class_name(class_name): train_index for class_name, train_index in train_class_to_idx.items()
    }

    test_label_mapping = {}
    for test_class_name, test_index in test_dataset.class_to_idx.items():
        normalized_name = normalize_class_name(test_class_name)
        if normalized_name not in train_normalized_mapping:
            raise ValueError(
                f"\nClass mismatch detected.\nTest class: {test_class_name}\nNormalized name: {normalized_name}\nThis class does not exist in the training dataset."
            )
        train_index = train_normalized_mapping[normalized_name]
        test_label_mapping[test_index] = train_index

    loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(train_classes))
    model.load_state_dict(checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint)
    model = model.to(device)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, test_labels in loader:
            images = images.to(device)
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)
            corrected_labels = torch.tensor(
                [test_label_mapping[label.item()] for label in test_labels],
                dtype=torch.long,
            )
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(corrected_labels.numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average="weighted", zero_division=0)
    recall = recall_score(all_labels, all_predictions, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_predictions, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_predictions, labels=list(range(len(train_classes))))
    classification_report_dict = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(train_classes))),
        target_names=train_classes,
        output_dict=True,
        zero_division=0,
    )

    print("\n")
    print("=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    print(f"Test Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision     : {precision * 100:.2f}%")
    print(f"Recall        : {recall * 100:.2f}%")
    print(f"F1 Score      : {f1 * 100:.2f}%")

    print("\n")
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(train_classes))),
        target_names=train_classes,
        zero_division=0,
    ))

    print("\n")
    print("=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    print("Rows = Actual class")
    print("Columns = Predicted class")
    print(cm)

    save_evaluation_results(accuracy, precision, recall, f1, train_classes, classification_report_dict, cm.tolist(), len(test_dataset))
    print(f"\nEvaluation results saved to: {RESULT_PATH}")
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
