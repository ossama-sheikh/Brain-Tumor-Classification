import torch
import torch.nn as nn
import torch.optim as optim
import os
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

def main():
    # 1. Hardware Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Optimized Image Pipeline (ImageNet Standards)
    transform = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Safe Windows Data Loaders (pin_memory dropped for CPU fallback)
    train_data = datasets.ImageFolder(os.path.join('MRI_Data', 'training'), transform=transform)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=4)

    test_data = datasets.ImageFolder(os.path.join('MRI_Data', 'testing'), transform=transform)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, num_workers=4)

    # 4. Model Setup (MobileNetV2 Transfer Learning)
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.last_channel, 4)  
    model = model.to(device)

    # 5. Optimizer & Criterion
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()

    # 6. Training Loop
    print(f"Starting MobileNetV2 Transfer Learning on {len(train_data)} images...")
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
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = (correct / total) * 100
        print(f"Epoch [{epoch+1}/5] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

    # 7. Save Weights
    torch.save(model.state_dict(), 'mobilenetv2_model.pth')
    print("\nMobileNetV2 model weights saved successfully as mobilenetv2_model.pth!")

    # 8. Evaluation Loop
    print("Evaluating MobileNetV2 model on test dataset...")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 9. Clear Metrics Display
    print("\n===== MOBILENETV2 RESULTS =====")
    print(classification_report(all_labels, all_preds, target_names=train_data.classes, digits=2))

    print("Raw Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

# Mandatory Windows Bootstrapping Safeguard
if __name__ == '__main__':
    main()