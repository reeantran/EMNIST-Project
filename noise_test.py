import torch
import numpy as np

from models.cnn_model import EMNIST_CNN
from utils.dataset_loader import get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_, test_loader = get_dataloaders()

model = EMNIST_CNN().to(device)
model.load_state_dict(torch.load("saved_models/emnist_cnn.pth"))
model.eval()

def add_noise(images, noise_level=1): # change noise level here

    noise = torch.randn_like(images) * noise_level
    noisy_images = images + noise

    return torch.clamp(noisy_images, -1, 1)

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = add_noise(images)

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total

print("Accuracy with noise:", accuracy)