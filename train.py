import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.classifier import BrainTumorModel

print("Starting training with EfficientNet...")

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Load Dataset
# -----------------------------
dataset = datasets.ImageFolder("data/Training", transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

print("Class labels:", dataset.classes)

# -----------------------------
# Model
# -----------------------------
model = BrainTumorModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# -----------------------------
# Loss + Optimizer
# -----------------------------
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(10):
    print(f"\nEpoch {epoch+1} starting...")

    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 50 == 0:
            print(f"Epoch {epoch+1}, Batch {i}, Loss: {loss.item()}")

# -----------------------------
# Save Model
# -----------------------------
torch.save(model.state_dict(), "models/model.pth")

print("✅ Training complete. Model saved!")