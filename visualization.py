import matplotlib.pyplot as plt

from utils.visualization import show_image

def show_image(image, label=None):

    image = image.squeeze()

    plt.imshow(image, cmap="gray")

    if label is not None:
        plt.title(f"Label: {label}")

    plt.axis("off")
    plt.show()

def show_predictions(images, preds, labels=None):

    for i in range(len(images)):

        plt.imshow(images[i].squeeze(), cmap="gray")

        if labels is not None:
            plt.title(f"Pred: {preds[i]} | True: {labels[i]}")
        else:
            plt.title(f"Pred: {preds[i]}")

        plt.axis("off")
        plt.show()