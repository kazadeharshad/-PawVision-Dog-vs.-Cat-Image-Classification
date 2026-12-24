
import torch
import torch.nn as nn
from torchvision import transforms
from pathlib import Path


# Model architecture
class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc_layers = nn.Sequential(

            nn.Linear(8 * 8 * 256, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)

        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)

        return x


# Load trained model
def load_model():

    model_path = Path(__file__).resolve().parent / "pawvision_cnn.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=torch.device("cpu"),
        weights_only=True
    )

    model = CNN()

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    class_names = checkpoint.get(
        "class_names",
        ["cats", "dogs"]
    )

    image_size = checkpoint.get("image_size", 128)

    return model, class_names, image_size


# Image preprocessing
def preprocess_image(image, image_size):

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    image_tensor = transform(image.convert("RGB"))

    return image_tensor.unsqueeze(0)


# Prediction
def predict_image(image, model, class_names, image_size):

    image_tensor = preprocess_image(image, image_size)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    predicted_label = class_names[predicted_class.item()]

    # Convert plural folder names to display names
    display_label = predicted_label.rstrip("s").capitalize()

    confidence = confidence.item() * 100

    return display_label, confidence
