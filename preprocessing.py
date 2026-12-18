from PIL import Image
from torchvision import transforms


def get_emnist_transform():

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    return transform


def preprocess_custom_image(image_path):

    transform = get_emnist_transform()

    image = Image.open(image_path)

    image = transform(image)

    image = image.unsqueeze(0)  # add batch dimension

    return image