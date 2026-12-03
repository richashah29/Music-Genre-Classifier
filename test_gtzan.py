from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from data_processing import get_mel_loaders
from nn_classification_model import PrimaryCNN, evaluate

genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

torch.manual_seed(30) #reproducibility

batch_size = 64
train_loader, val_loader, test_loader, genres = get_mel_loaders(npz_path="processed_data/mel_splits.npz", batch_size=batch_size)

best_model = PrimaryCNN()
best_model.load_state_dict(torch.load("model_CNN_bs64_lr0.001_epoch26"))

criterion = nn.CrossEntropyLoss()

test_acc, test_loss, all_preds, all_labels = evaluate(best_model, test_loader, criterion)

print(f"Final Test Accuracy: {test_acc*100:.2f}%")

# 6. Print classification breakdown across all 10 genres
print("--- Primary 2D CNN Classification Report (GTZAN Test) ---")
print(classification_report(all_labels, all_preds, target_names=genres, digits=3))

# 7. Generate and save the confusion matrix plot for your report
cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(10, 8))
cmp = ConfusionMatrixDisplay.from_predictions(all_labels, all_preds, display_labels=genres, ax=ax)
plt.title(f"CNN GTZAN Test Confusion Matrix (Acc: {test_acc*100:.2f}%)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

save_fig_path = Path("processed_data/cnn_gtzan_test_confusion_matrix.png")
plt.savefig(save_fig_path, dpi=300)
plt.show()

print(f"Confusion matrix figure successfully saved to: {save_fig_path}")