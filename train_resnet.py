import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# 1. Hardware Initialization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. ResNet18 Specific Image Normalization (ImageNet Standards)
transform = transforms.Compose([
    transforms.Resize((224, 224)), # Maintained 224x224 for ResNet architecture
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 3. Data Loading Partition
train_dir = os.path.join('MRI_Data', 'training')
test_dir = os.path.join('MRI_Data', 'testing')

train_data = datasets.ImageFolder(train_dir, transform=transform)
test_data = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# 4. Load Pre-trained ResNet18 and Modify Final Fully Connected Layer
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 4) # 4 tumor classes
model = model.to(device)

# 5. Loss Function and Optimizer Settings
optimizer = optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss()

# 6. Training Loop with Live Metrics Tracking
print(f"Starting ResNet18 Transfer Learning on {len(train_data)} images...")
for epoch in range(5):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = (correct / total) * 100
    print(f"Epoch [{epoch+1}/5] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

# 7. Save Final Model Parameters
torch.save(model.state_dict(), 'resnet18_model.pth')
print("\nResNet18 model weights saved successfully as resnet18_model.pth!")

# 8. Evaluation Loop to Collect Test Metrics
print("Evaluating ResNet18 model on test dataset...")
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        
        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# 9. Print Text Classification Report
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
print("\n===== RESNET18 RESULTS =====")
print(classification_report(y_true, y_pred, target_names=classes))

# 10. Compute and Save the Confusion Matrix Plot
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', # Switched to Blues for ResNet identification
            xticklabels=classes, yticklabels=classes)

plt.title('ResNet18 Confusion Matrix')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()

plt.savefig('resnet18_confusion_matrix.png', dpi=300)
print("Confusion matrix plot saved successfully as 'resnet18_confusion_matrix.png'!")
plt.show()