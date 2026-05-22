import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import os

# ==========================================
# 1. Custom Model Architectures
# ==========================================
class CNNBaseline(nn.Module):
    def __init__(self):
        super(CNNBaseline, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 50 * 50, 128), nn.ReLU(), nn.Linear(128, 4)
        )
    def forward(self, x): 
        return self.classifier(self.features(x))

class ANNModel(nn.Module):
    def __init__(self):
        super(ANNModel, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(200 * 200 * 3, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 4)
        )
    def forward(self, x): 
        return self.network(x)

# ==========================================
# 2. Flexible Evaluation Function
# ==========================================
def run_eval(model, weights_path, name, transform, test_dir, device):
    if not os.path.exists(weights_path):
        print(f"\n[SKIPPED] {name}: Weight file '{weights_path}' not found.")
        return

    test_data = datasets.ImageFolder(test_dir, transform=transform)
    # Using num_workers=4 for faster image processing
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, num_workers=4)
    
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            
    print(f"\n===== {name.upper()} RESULTS =====")
    print(classification_report(y_true, y_pred, target_names=test_data.classes, digits=2))
    print("Raw Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

# ==========================================
# 3. Main Execution Block
# ==========================================
def main():
    # Setup Device and Paths
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = os.path.join('MRI_Data', 'testing')

    if not os.path.exists(test_dir):
        print(f"Error: Testing folder directory not found at '{test_dir}'")
        return

    # Data Pipelines
    transform_custom = transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    transform_tl = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print(f"Starting evaluations on device: {device}")

    # --- Custom Models ---
    run_eval(ANNModel(), 'ann_model.pth', "ANN (Comparative)", transform_custom, test_dir, device)
    run_eval(CNNBaseline(), 'cnn_baseline_model.pth', "CNN (Baseline)", transform_custom, test_dir, device)
    run_eval(CNNBaseline(), 'cnn_augmented_model.pth', "CNN (Augmented)", transform_custom, test_dir, device)

    # --- Transfer Learning Models ---
    resnet = models.resnet18()
    resnet.fc = nn.Linear(resnet.fc.in_features, 4)
    run_eval(resnet, 'resnet18_model.pth', "ResNet18 (Transfer)", transform_tl, test_dir, device)

    mobilenet = models.mobilenet_v2()
    mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, 4)
    run_eval(mobilenet, 'mobilenetv2_model.pth', "MobileNetV2 (Transfer)", transform_tl, test_dir, device)

# Mandatory Bootstrap Guard for Windows Multiprocessing
if __name__ == '__main__':
    main()