import os
import torch

from models.cnn_model import EMNIST_CNN
from utils.preprocessing import preprocess_custom_image
from utils.label_mapping import label_to_char

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EMNIST_CNN().to(device)
model.load_state_dict(torch.load("saved_models/emnist_cnn.pth"))
model.eval()

folder = "custom_samples"

for filename in os.listdir(folder):

    path = os.path.join(folder, filename)

    image = preprocess_custom_image(path).to(device)

    with torch.no_grad():

        output = model(image)

        pred = torch.argmax(output).item()

    character = label_to_char(pred)

    print(f"{filename} -> predicted: {character}")