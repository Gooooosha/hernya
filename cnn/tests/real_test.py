import torch
import torchvision.transforms as transforms
from PIL import Image

from cnn.arch import SimpleCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN()
model.load_state_dict(torch.load("model_weights.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])


def prepare_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)
    return image.to(device)


image_path = "flag.png"
image_tensor = prepare_image(image_path)
print(image_tensor)

with torch.no_grad():
    output = model(image_tensor)
    prob = output.item()
    pred = int(prob > 0.5)

print(f"Stego probability: {prob:.4f}")
print("Prediction:", "STEGO" if pred == 1 else "CLEAN")

print("Input shape:", image_tensor.shape)
