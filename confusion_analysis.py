import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from models.cnn_model import EMNIST_CNN
from utils.dataset_loader import get_dataloaders

from utils.label_mapping import label_to_char, get_all_characters

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_, test_loader = get_dataloaders()

model = EMNIST_CNN().to(device)
model.load_state_dict(torch.load("saved_models/emnist_cnn.pth"))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

characters = get_all_characters()

plt.figure(figsize=(10,10))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks(range(len(characters)), characters, rotation=90)
plt.yticks(range(len(characters)), characters)
plt.colorbar()
plt.show()

# find most confused pairs
cm_no_diag = cm.copy()
np.fill_diagonal(cm_no_diag, 0)

most_confused = np.unravel_index(np.argmax(cm_no_diag), cm_no_diag.shape)

c1, c2 = most_confused

print("Most confused characters:",
      label_to_char(c1),
      "and",
      label_to_char(c2))
print("Confusion count:", cm_no_diag[most_confused])