
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

from src.text import clean_text


# Paths
DATA_PATH = ROOT / "data" / "raw" / "tickets.csv"
MODEL_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Load tickets
df = pd.read_csv(DATA_PATH)

X = df["ticket_text"].fillna("").astype(str)
y = df["category"].astype(str)

# Same stratified split as Classifier 1
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Light cleaning only: no stemming or stop-word removal
X_train_clean = X_train.apply(clean_text).tolist()
X_test_clean = X_test.apply(clean_text).tolist()

# Load sentence embedding model
print("Loading all-MiniLM-L6-v2...")
sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate sentence embeddings
print("Encoding training tickets...")
X_train_embeddings = sentence_model.encode(
    X_train_clean,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("Encoding testing tickets...")
X_test_embeddings = sentence_model.encode(
    X_test_clean,
    convert_to_numpy=True,
    show_progress_bar=True
)

# Verify embedding dimension
assert X_train_embeddings.shape[1] == 384
assert X_test_embeddings.shape[1] == 384

print("Training embedding shape:", X_train_embeddings.shape)
print("Testing embedding shape:", X_test_embeddings.shape)
print("384-column check passed.")

# Convert category labels to integer class indices
labels = sorted(y.unique())
label_to_index = {label: index for index, label in enumerate(labels)}

y_train_indices = y_train.map(label_to_index).to_numpy()
y_test_indices = y_test.map(label_to_index).to_numpy()

# Convert data to PyTorch tensors
X_train_tensor = torch.tensor(
    X_train_embeddings,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_embeddings,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train_indices,
    dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test_indices,
    dtype=torch.long
)


# Define the neural network
class TicketMLP(nn.Module):

    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.30),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.20),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


model = TicketMLP(
    input_dim=384,
    num_classes=len(labels)
)

# Loss function and optimiser
criterion = nn.CrossEntropyLoss()

learning_rate = 0.001

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

print("Learning rate:", learning_rate)
print("Regularization: Dropout (0.30 and 0.20)")
print("Training for 150 epochs...")


# Train the neural network
epochs = 150
loss_history = []

model.train()

for epoch in range(epochs):

    # 1. Clear gradients
    optimizer.zero_grad()

    # 2. Forward pass
    outputs = model(X_train_tensor)

    # 3. Calculate loss using raw logits and integer labels
    loss = criterion(outputs, y_train_tensor)

    # 4. Backward pass
    loss.backward()

    # 5. Update model parameters
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        epoch_loss = loss.item()
        loss_history.append({
            "epoch": epoch + 1,
            "training_loss": epoch_loss
        })

        print(
            f"Epoch {epoch + 1:3d}/{epochs} "
            f"| Training Loss: {epoch_loss:.4f}"
        )


# Save training loss history
loss_df = pd.DataFrame(loss_history)

loss_df.to_csv(
    PROCESSED_DIR / "ticket_mlp_training_loss.csv",
    index=False
)


# Evaluate on the test set
model.eval()

with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_predictions = torch.argmax(test_logits, dim=1)

y_pred_indices = test_predictions.numpy()
y_pred = [labels[index] for index in y_pred_indices]

print("\nCLASSIFIER 2: SENTENCE EMBEDDINGS + PYTORCH NETWORK")
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    )
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    labels=labels,
    average="macro"
)

print("Macro-F1:", round(macro_f1, 4))

print("\nConfusion Matrix:")
print(labels)
print(confusion_matrix(y_test, y_pred, labels=labels))


# Save test predictions for error analysis
predictions_df = pd.DataFrame({
    "ticket_text": X_test.values,
    "true_category": y_test.values,
    "predicted_category": y_pred
})

predictions_df.to_csv(
    PROCESSED_DIR / "ticket_mlp_test_predictions.csv",
    index=False
)


# Save model weights and class information
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": 384,
        "num_classes": len(labels),
        "labels": labels
    },
    MODEL_DIR / "ticket_mlp_v1.pt"
)

print("\nModel saved: models/ticket_mlp_v1.pt")
print("Training loss saved: data/processed/ticket_mlp_training_loss.csv")
print("Test predictions saved: data/processed/ticket_mlp_test_predictions.csv")
