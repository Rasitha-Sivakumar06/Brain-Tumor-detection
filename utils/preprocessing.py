import torch
from torchvision import transforms
from PIL import Image
from models.classifier import BrainTumorModel

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BrainTumorModel()
model.load_state_dict(torch.load("models/model.pth", map_location=device))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Class names (IMPORTANT)
class_names = ["glioma", "meningioma", "notumor", "pituitary"]

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

    return class_names[pred.item()], confidence.item()