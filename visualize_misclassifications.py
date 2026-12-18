import torch
import matplotlib.pyplot as plt

from models.cnn_model import EMNIST_CNN
from utils.dataset_loader import get_dataloaders
from utils.label_mapping import label_to_char

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load test data
_, test_loader = get_dataloaders()

# load trained model
model = EMNIST_CNN().to(device)
model.load_state_dict(torch.load("saved_models/emnist_cnn.pth"))
model.eval()

misclassified_images = []
misclassified_true = []
misclassified_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1).cpu()

        for i in range(len(preds)):

            if preds[i] != labels[i]:

                misclassified_images.append(images[i].cpu())
                misclassified_true.append(labels[i].item())
                misclassified_pred.append(preds[i].item())

        if len(misclassified_images) >= 10:
            break


# display mistakes
for i in range(len(misclassified_images)):

    image = misclassified_images[i].squeeze()

    true_char = label_to_char(misclassified_true[i])
    pred_char = label_to_char(misclassified_pred[i])

    plt.imshow(image, cmap="gray")
    plt.title(f"True: {true_char} | Pred: {pred_char}")
    plt.axis("off")
    plt.show()