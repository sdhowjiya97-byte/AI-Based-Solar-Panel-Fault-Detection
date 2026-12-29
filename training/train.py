from pathlib import Path

import json
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    Subset
)

from torchvision import (
    datasets,
    transforms,
    models
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = (
    PROJECT_DIR
    / "dataset"
    / "PVF-10"
    / "PVF_10_112x112"
    / "train"
)

TEST_DIR = (
    PROJECT_DIR
    / "dataset"
    / "PVF-10"
    / "PVF_10_112x112"
    / "test"
)

MODEL_DIR = (
    PROJECT_DIR
    / "model"
)

MODEL_DIR.mkdir(
    exist_ok=True
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "solar_resnet18_best.pth"
)

HISTORY_PATH = (
    MODEL_DIR
    / "training_history.json"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 112

BATCH_SIZE = 32

EPOCHS = 10

VALIDATION_SPLIT = 0.10

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)

print("SolarGuard AI - ResNet-18 Training")

print("=" * 60)

print(f"Device: {device}")

print(f"Epochs: {EPOCHS}")

print(f"Batch size: {BATCH_SIZE}")

print(
    f"Validation split: "
    f"{VALIDATION_SPLIT * 100:.0f}%"
)

print("=" * 60)


# ============================================================
# CHECK DATASET PATHS
# ============================================================

if not TRAIN_DIR.exists():

    raise FileNotFoundError(
        f"Training dataset not found:\n{TRAIN_DIR}"
    )


if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Test dataset not found:\n{TEST_DIR}"
    )


# ============================================================
# TRAINING TRANSFORM
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# VALIDATION TRANSFORM
# ============================================================

validation_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD FULL TRAINING DATASET
# ============================================================

full_dataset = datasets.ImageFolder(

    root=TRAIN_DIR,

    transform=train_transform
)


print("\nDataset information:")

print(
    f"Total training images: "
    f"{len(full_dataset)}"
)


print(
    f"Number of classes: "
    f"{len(full_dataset.classes)}"
)


# ============================================================
# CLASS INFORMATION
# ============================================================

print("\nClasses:")

for index, class_name in enumerate(
    full_dataset.classes
):

    print(
        f"{index}: {class_name}"
    )


# ============================================================
# CREATE STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

targets = np.array(
    full_dataset.targets
)


train_indices = []

validation_indices = []


for class_index in range(
    len(full_dataset.classes)
):

    class_indices = np.where(
        targets == class_index
    )[0]

    # Reproducible shuffle

    rng = np.random.default_rng(
        SEED + class_index
    )

    rng.shuffle(
        class_indices
    )

    validation_count = max(
        1,
        int(
            len(class_indices)
            * VALIDATION_SPLIT
        )
    )

    class_validation_indices = (
        class_indices[
            :validation_count
        ]
    )

    class_train_indices = (
        class_indices[
            validation_count:
        ]
    )

    validation_indices.extend(
        class_validation_indices.tolist()
    )

    train_indices.extend(
        class_train_indices.tolist()
    )


# Shuffle final indices

random.Random(SEED).shuffle(
    train_indices
)

random.Random(SEED).shuffle(
    validation_indices
)


print("\nDataset split:")

print(
    f"Training images: "
    f"{len(train_indices)}"
)

print(
    f"Validation images: "
    f"{len(validation_indices)}"
)

print(
    f"Test images: 554 "
    f"(untouched)"
)


# ============================================================
# CREATE VALIDATION DATASET
#
# Validation images must NOT receive random augmentation.
# ============================================================

validation_full_dataset = datasets.ImageFolder(

    root=TRAIN_DIR,

    transform=validation_transform
)


# ============================================================
# CREATE SUBSETS
# ============================================================

train_dataset = Subset(

    full_dataset,

    train_indices
)


validation_dataset = Subset(

    validation_full_dataset,

    validation_indices
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0
)


validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


# ============================================================
# CLASS-WEIGHTED LOSS
#
# Calculate weights ONLY from the training portion.
# Validation data is not used for calculating weights.
# ============================================================

training_targets = targets[
    train_indices
]


class_counts = np.bincount(

    training_targets,

    minlength=len(
        full_dataset.classes
    )
)


class_counts_tensor = torch.tensor(

    class_counts,

    dtype=torch.float32
)


class_weights = (
    len(training_targets)
    /
    (
        len(class_counts)
        *
        class_counts_tensor
    )
)


class_weights = class_weights.to(
    device
)


print("\nTraining class counts:")

for index, count in enumerate(
    class_counts
):

    print(
        f"{full_dataset.classes[index]}: "
        f"{count}"
    )


print("\nClass weights:")

for index, weight in enumerate(
    class_weights
):

    print(
        f"{full_dataset.classes[index]}: "
        f"{weight.item():.4f}"
    )


# ============================================================
# LOAD RESNET-18
# ============================================================

print("\nLoading ResNet-18...")


model = models.resnet18(

    weights=models.ResNet18_Weights.DEFAULT
)


number_of_classes = len(
    full_dataset.classes
)


# Replace final classification layer

model.fc = nn.Linear(

    model.fc.in_features,

    number_of_classes
)


model = model.to(
    device
)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss(

    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = {

    "epoch": [],

    "train_loss": [],

    "train_accuracy": [],

    "validation_loss": [],

    "validation_accuracy": []

}


best_validation_accuracy = 0.0


# ============================================================
# TRAINING LOOP
# ============================================================

print("\n")

print("=" * 60)

print("Starting training...")

print("=" * 60)


for epoch in range(
    EPOCHS
):


    # ========================================================
    # TRAINING
    # ========================================================

    model.train()


    running_train_loss = 0.0

    train_correct = 0

    train_total = 0


    for batch_index, (
        images,
        labels
    ) in enumerate(
        train_loader
    ):


        images = images.to(
            device
        )

        labels = labels.to(
            device
        )


        # Clear gradients

        optimizer.zero_grad()


        # Forward pass

        outputs = model(
            images
        )


        # Calculate loss

        loss = criterion(
            outputs,
            labels
        )


        # Backpropagation

        loss.backward()


        # Update weights

        optimizer.step()


        # Accumulate loss

        running_train_loss += (
            loss.item()
        )


        # Predictions

        predictions = torch.argmax(

            outputs,

            dim=1
        )


        train_total += (
            labels.size(0)
        )


        train_correct += (

            predictions == labels

        ).sum().item()


        # Progress

        if (
            (batch_index + 1) % 20
            == 0
        ):

            print(

                f"Epoch "
                f"[{epoch + 1}/{EPOCHS}] "
                f"Batch "
                f"[{batch_index + 1}/"
                f"{len(train_loader)}] "
                f"Loss: "
                f"{loss.item():.4f}"

            )


    # ========================================================
    # TRAINING METRICS
    # ========================================================

    train_loss = (

        running_train_loss
        /
        len(train_loader)

    )


    train_accuracy = (

        100
        *
        train_correct
        /
        train_total

    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    running_validation_loss = 0.0

    validation_correct = 0

    validation_total = 0


    with torch.no_grad():


        for images, labels in (
            validation_loader
        ):


            images = images.to(
                device
            )

            labels = labels.to(
                device
            )


            # Forward pass

            outputs = model(
                images
            )


            # Validation loss

            loss = criterion(

                outputs,

                labels
            )


            running_validation_loss += (
                loss.item()
            )


            # Predictions

            predictions = torch.argmax(

                outputs,

                dim=1
            )


            validation_total += (
                labels.size(0)
            )


            validation_correct += (

                predictions == labels

            ).sum().item()


    # ========================================================
    # VALIDATION METRICS
    # ========================================================

    validation_loss = (

        running_validation_loss
        /
        len(validation_loader)

    )


    validation_accuracy = (

        100
        *
        validation_correct
        /
        validation_total

    )


    # ========================================================
    # UPDATE SCHEDULER
    # ========================================================

    scheduler.step(
        validation_accuracy
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history["epoch"].append(
        epoch + 1
    )

    history["train_loss"].append(
        round(train_loss, 6)
    )

    history["train_accuracy"].append(
        round(train_accuracy, 4)
    )

    history["validation_loss"].append(
        round(validation_loss, 6)
    )

    history["validation_accuracy"].append(
        round(validation_accuracy, 4)
    )


    # ========================================================
    # PRINT EPOCH RESULTS
    # ========================================================

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    print("\n")

    print(
        f"Epoch {epoch + 1} completed"
    )

    print(
        f"Training Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Training Accuracy: "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{validation_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{validation_accuracy:.2f}%"
    )

    print(
        f"Learning Rate: "
        f"{current_lr:.7f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if (
        validation_accuracy
        >
        best_validation_accuracy
    ):

        best_validation_accuracy = (
            validation_accuracy
        )


        torch.save(

            {

                "model_state_dict":
                    model.state_dict(),

                "classes":
                    full_dataset.classes,

                "class_to_idx":
                    full_dataset.class_to_idx,

                "best_validation_accuracy":
                    best_validation_accuracy,

                "epoch":
                    epoch + 1,

                "image_size":
                    IMAGE_SIZE,

                "architecture":
                    "ResNet-18"

            },

            BEST_MODEL_PATH
        )


        print(
            "\n*** Best model saved ***"
        )

        print(
            f"Best validation accuracy: "
            f"{best_validation_accuracy:.2f}%"
        )

        print(
            f"Saved to:\n"
            f"{BEST_MODEL_PATH}"
        )


    print("-" * 60)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(

        history,

        file,

        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")

print("=" * 60)

print("TRAINING COMPLETED")

print("=" * 60)


print(
    f"Best Validation Accuracy: "
    f"{best_validation_accuracy:.2f}%"
)


print(
    f"\nBest model saved to:"
)

print(
    BEST_MODEL_PATH
)


print(
    f"\nTraining history saved to:"
)

print(
    HISTORY_PATH
)


print("\n")

print(
    "IMPORTANT:"
)

print(
    "The 554-image test set was NOT used "
    "during training or validation."
)

print(
    "Use evaluate.py to perform the final "
    "test evaluation."
)

print("=" * 60)