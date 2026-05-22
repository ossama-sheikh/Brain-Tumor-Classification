import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# 1. Enhanced Data Transformation (Data Augmentation)
train_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.RandomRotation(15),      # Rotate +/- 15 degrees
    transforms.RandomHorizontalFlip(),  # Flip image horizontally
    transforms.ColorJitter(brightness=0.1, contrast=0.1), # Small lighting changes
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# 2. Load Data
train_dir = os.path.join('MRI_Data', 'training')
test_dir = os.path.join('MRI_Data', 'testing')

train_data = datasets.ImageFolder(train_dir, transform=train_transform)
test_data = datasets.ImageFolder(test_dir, transform=test_transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# 3. Model Definition (Same CNN Architecture)
class CNNBaseline(nn.Module):
    def __init__(self):
        super(CNNBaseline, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), 
            nn.ReLU(), 
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), 
            nn.ReLU(), 
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), 
            nn.Linear(64 * 50 * 50, 128), 
            nn.ReLU(), 
            nn.Linear(128, 4)
        )
        
    def forward(self, x): 
        return self.classifier(self.features(x))

# 4. Initialize Hardware and Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNBaseline().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Training Loop with Live Metrics
print(f"Starting Training on {len(train_data)} images with Data Augmentation...")
for epoch in range(20):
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
    print(f"Epoch [{epoch+1}/20] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

# 6. Save the Augmented Model
torch.save(model.state_dict(), 'cnn_augmented_model.pth')
print("\nAugmented model saved as cnn_augmented_model.pth!")

# 7. Evaluation Loop to Collect Test Metrics
print("Evaluating augmented model on test dataset...")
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

# 8. Print Text Classification Report
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
print("\n===== CNN (Augmented) RESULTS =====")
print(classification_report(y_true, y_pred, target_names=classes))

# 9. Compute and Save the Confusion Matrix Plot
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', # Switched to Oranges to visually distinguish from baseline
            xticklabels=classes, yticklabels=classes)

plt.title('Augmented CNN Confusion Matrix')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()

plt.savefig('cnn_augmented_confusion_matrix.png', dpi=300)
print("Confusion matrix plot saved successfully as 'cnn_augmented_confusion_matrix.png'!")
plt.show()