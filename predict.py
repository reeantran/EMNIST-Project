import torch
from PIL import Image
from torchvision import transforms

from models.cnn_model import EMNIST_CNN

from utils.label_mapping import label_to_char

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EMNIST_CNN().to(device)
model.load_state_dict(torch.load("saved_models/emnist_cnn.pth"))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

image = Image.open("sample.png")

image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():

    output = model(image)

    prediction = torch.argmax(output).item()

    character = label_to_char(prediction)

print("Predicted character:", character)