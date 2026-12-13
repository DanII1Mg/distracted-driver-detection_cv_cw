"""	На основе предсказаний считает Accuracy и F1-macro, сохраняет отчёты по классам и водителям, строит матрицу ошибок."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from .constants import CLASS_NAMES, NUM_CLASSES
from .engine import get_predictions


def evaluate_model(model, loader, dataframe, device, output, split='val'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    y, pred, prob = get_predictions(model, loader, device)
    if not np.array_equal(y, dataframe.label.to_numpy()):
        raise ValueError('Prediction order does not match dataframe')
    labels = list(range(NUM_CLASSES))
    report = pd.DataFrame(classification_report(y, pred, labels=labels,
                          target_names=list(CLASS_NAMES.values()), zero_division=0, output_dict=True)).T
    cm = confusion_matrix(y, pred, labels=labels)
    rows = dataframe.reset_index(drop=True).copy()
    rows['prediction'] = pred
    rows['predicted_class'] = [CLASS_NAMES[f'c{x}'] for x in pred]
    rows['confidence'] = prob.max(axis=1)
    rows['correct'] = y == pred
    drivers = pd.DataFrame([dict(subject=s, images=len(g), accuracy=accuracy_score(g.label, g.prediction),
              f1_macro=f1_score(g.label, g.prediction, labels=labels, average='macro', zero_division=0))
              for s, g in rows.groupby('subject')])
    errors = pd.DataFrame([dict(true_class=CLASS_NAMES[f'c{i}'], predicted_class=CLASS_NAMES[f'c{j}'],
              count=int(cm[i,j]), error_rate=cm[i,j]/max(1, cm[i].sum()))
              for i in labels for j in labels if i != j])
    report.to_csv(output / 'classification_report.csv')
    drivers.to_csv(output / 'driver_metrics.csv', index=False)
    errors.to_csv(output / 'classification_errors.csv', index=False)
    rows.drop(columns='image_path').to_csv(output / f'{split}_predictions.csv', index=False)
    np.save(output / 'confusion_matrix.npy', cm)
    np.save(output / f'{split}_probabilities.npy', prob)
    summary = dict(split=split, accuracy=accuracy_score(y, pred),
                   f1_macro=f1_score(y, pred, labels=labels, average='macro', zero_division=0))
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2))
    # Headless figures for Docker/Colab and review, no interactive plotting required.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    for matrix, fmt, name in [(cm, 'd', 'confusion_matrix'),
                              (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), '.1%', 'confusion_matrix_normalized')]:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(matrix, annot=True, fmt=fmt, cmap='Blues', xticklabels=list(CLASS_NAMES), yticklabels=list(CLASS_NAMES), ax=ax)
        ax.set(xlabel='Predicted class', ylabel='True class', title=f'{name} — {split}')
        fig.tight_layout()
        fig.savefig(output / f'{name}.png')
        plt.close(fig)
    return summary, report, drivers, cm
