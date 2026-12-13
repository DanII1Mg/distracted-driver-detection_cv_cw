"""	Выполняет одну эпоху. Здесь находятся model(images), вычисление ошибки, loss.backward() и optimizer.step(). 
Здесь же проходят валидация и получение предсказаний."""
import torch
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score
from .constants import NUM_CLASSES

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    progress_bar = tqdm(loader, desc="Training")

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

        progress_bar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    epoch_f1 = f1_score(
        all_labels, all_predictions,
        average="macro",
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1

def validate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Validation"):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    epoch_f1 = f1_score(
        all_labels, all_predictions,
        average="macro",
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1

def get_predictions(model, loader, device):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Inference"):

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )
