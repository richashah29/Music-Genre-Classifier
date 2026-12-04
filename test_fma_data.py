from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from data_processing import get_mel_loaders
from nn_classification_model import PrimaryCNN, evaluate


torch.manual_seed(30) # For reproducibility

batch_size = 64

train_loader, val_loader, fma_mel_loader, genres = get_mel_loaders(npz_path="fma_processed_data/fma_mel_test.npz", batch_size=batch_size)

fma_csv_path = Path("fma_processed_data/fma_features_3_sec_cleaned.csv")
fma_df = pd.read_csv(fma_csv_path)

genre_to_index = {genre: idx for idx, genre in enumerate(genres)}

fma_df["idx_rep_label"] = fma_df["label"].map(genre_to_index).astype(int)

ignore_cols = {"filename", "length", "label", "track_id", "idx_rep_label"}
feature_cols = [c for c in fma_df.columns if c not in ignore_cols]

X_fma_rf = fma_df[feature_cols].to_numpy()
label_fma_rf = fma_df["idx_rep_label"].to_numpy()

best_cnn = PrimaryCNN()
best_cnn.load_state_dict(torch.load("processed_data/model_CNN_bs64_lr0.001_epoch26"))

criterion = nn.CrossEntropyLoss()

cnn_acc, cnn_loss, cnn_preds, cnn_labels = evaluate(best_cnn, fma_mel_loader, criterion)

rf_model = joblib.load("processed_data/random_forest_baseline.joblib")
rf_preds = rf_model.predict(X_fma_rf)
rf_acc = accuracy_score(label_fma_rf, rf_preds)

print("==================================================")
print(f"OUT-OF-DISTRIBUTION (FMA) PERFORMANCE SUMMARY")
print(f"Random Forest Baseline Accuracy: {rf_acc * 100:.2f}%")
print(f"Primary 2D CNN Accuracy:         {cnn_acc * 100:.2f}% | Loss: {cnn_loss:.4f}")
print("==================================================\n")

print("--- 2D CNN Classification Report (FMA Modern Data) ---")
print(classification_report(cnn_labels, cnn_preds, target_names=genres, digits=3))

fig_rf, ax_rf = plt.subplots(figsize=(10, 8))
cm_rf = ConfusionMatrixDisplay.from_predictions(label_fma_rf, rf_preds, display_labels=genres, ax=ax_rf)
plt.title(f"RF Baseline (FMA Acc: {rf_acc*100:.1f}%)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("rf_fma_cm.png", dpi=300)
plt.show()

fig_cnn, ax_cnn = plt.subplots(figsize=(10, 8))
cm_cnn = ConfusionMatrixDisplay.from_predictions(cnn_labels, cnn_preds, display_labels=genres, ax=ax_cnn)
plt.title(f"2D CNN (FMA Acc: {cnn_acc*100:.1f}%)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("cnn_fma_cm.png", dpi=300)
plt.show()

print("Out-of-distribution evaluation complete! Figure saved to 'fma_confusion_matrices.png'.")