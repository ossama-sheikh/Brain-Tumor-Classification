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

# 1. Setup Device (Use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Data Transformation (Resize to 200x200 and Normalize)
transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# 3. Load Datasets from your 'MRI_Data' folder
train_dir = os.path.join('MRI_Data', 'training')
test_dir = os.path.join('MRI_Data', 'testing')

train_data = datasets.ImageFolder(train_dir, transform=transform)
test_data = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# 4. Define the CNN Baseline Architecture
class CNNBaseline(nn.Module):
    def __init__(self):
        super(CNNBaseline, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), # Output: 32 x 100 x 100
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # Output: 64 x 50 x 50
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 50 * 50, 128),
            nn.ReLU(),
            nn.Linear(128, 4) # 4 classes: glioma, meningioma, notumor, pituitary
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 5. Initialize Model, Loss, and Optimizer
model = CNNBaseline().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Training Loop (20 Epochs)
print(f"Starting training on {len(train_data)} images...")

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
    
    accuracy = 100 * correct / total
    print(f"Epoch [{epoch+1}/20] - Loss: {running_loss/len(train_loader):.4f} - Accuracy: {accuracy:.2f}%")

print("Training Complete!")

# 7. Save the Model Weights
torch.save(model.state_dict(), 'cnn_baseline_model.pth')
print("Model saved as cnn_baseline_model.pth")

# 8. Evaluation Loop to Collect Test Predictions
print("Evaluating model on test dataset to generate confusion matrix...")
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        
        # Extend the lists with ground truths and predictions (move to CPU and convert to numpy)
        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

# Convert gathered lists to numpy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# 9. Print text classification report to console
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
print("\n===== CNN (Baseline) RESULTS =====")
print(classification_report(y_true, y_pred, target_names=classes))

# 10. Compute and plot the Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=classes, yticklabels=classes)

plt.title('Baseline CNN Confusion Matrix')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()

# 11. Save the matrix image directly into your project directory
plt.savefig('cnn_baseline_confusion_matrix.png', dpi=300)
print("Confusion matrix plot saved successfully as 'cnn_baseline_confusion_matrix.png'!")
plt.show()