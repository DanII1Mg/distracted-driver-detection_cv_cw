"""Показывает примеры предсказаний."""

import matplotlib.pyplot as plt
from PIL import Image
from .constants import SEED

def show_predictions(dataframe, n=10):

    n = min(n, len(dataframe))

    if n == 0:
        print("Нет изображений для отображения")
        return

    samples = dataframe.sample(
        n,
        random_state=SEED
    )

    fig, axes = plt.subplots(
        (n + 4) // 5,
        5,
        figsize=(20, 4 * ((n + 4) // 5)),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, row) in zip(
        axes.flat,
        samples.iterrows()
    ):

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        ax.imshow(image)

        color = "green" if row["correct"] else "red"

        ax.set_title(
            f"True: {row['class_name']}\n"
            f"Pred: {row['predicted_class']}\n"
            f"Confidence: {row['confidence']:.1%}",
            color=color,
            fontsize=10
        )

    plt.tight_layout()
    plt.show()
