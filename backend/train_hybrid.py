import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import cv2
import numpy as np
from tqdm import tqdm
import random

print("🔥 Training Hybrid Model (CNN + Hand Features)")
print("="*60)

DATASET_PATH = r'C:/Users/kaiva/Desktop/asl-recognition-web/dataset/asl_alphabet_train'
CHECKPOINT_DIR = '../checkpoints'
SAMPLES_PER_CLASS = 1000
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"📱 Device: {device}")

# ASL classes
CLASSES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
           'del', 'nothing', 'space']

# Use OpenCV HOG features instead of MediaPipe landmarks
def extract_hand_features(image_path):
    """Extract hand features using OpenCV HOG (no MediaPipe conflicts!)"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Resize for consistent features
        gray = cv2.resize(gray, (128, 128))
        
        # Extract HOG (Histogram of Oriented Gradients) features
        win_size = (128, 128)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        features = hog.compute(gray)
        
        if features is not None:
            return features.flatten().astype(np.float32)
        
        return None
    except Exception as e:
        return None

print("✅ Using OpenCV HOG features (no TensorFlow conflicts!)")

class HybridModel(nn.Module):
    """Combines CNN features with HOG hand features"""
    def __init__(self, num_classes=29, hog_feature_size=8100):  # Changed from 3780 to 8100
        super(HybridModel, self).__init__()
        
        # Load pre-trained ResNet18
        resnet = models.resnet18(weights='IMAGENET1K_V1')
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Freeze early layers for faster training
        for param in list(self.resnet_features.parameters())[:-20]:
            param.requires_grad = False
        
        # HOG feature processing (8100 -> 512 -> 128)
        self.hog_fc = nn.Sequential(
            nn.Linear(hog_feature_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # Fusion layer (512 ResNet + 128 HOG = 640)
        self.fusion = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, image, hog_features):
        # Extract image features
        img_features = self.resnet_features(image)
        img_features = img_features.view(img_features.size(0), -1)
        
        # Process HOG features
        hog_feat = self.hog_fc(hog_features)
        
        # Combine features
        combined = torch.cat([img_features, hog_feat], dim=1)
        output = self.fusion(combined)
        
        return output

class ASLHybridDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list  # List of (image_path, hog_features, label)
        self.transform = transform
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        img_path, hog_features, label = self.data_list[idx]
        
        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        hog_features = torch.tensor(hog_features, dtype=torch.float32)
        
        return image, hog_features, label

# Data augmentation
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("\n📂 Loading dataset and extracting HOG features...")
print("   This will take 3-5 minutes...")

data_list = []
skipped = 0
random.seed(42)

for class_idx, class_name in enumerate(tqdm(CLASSES, desc="Processing classes")):
    class_path = os.path.join(DATASET_PATH, class_name)
    if not os.path.exists(class_path):
        print(f"⚠️ Warning: {class_name} folder not found")
        continue
    
    imgs = [os.path.join(class_path, f) for f in os.listdir(class_path) 
            if f.lower().endswith('.jpg')]
    
    # Sample images
    sampled = random.sample(imgs, min(SAMPLES_PER_CLASS, len(imgs)))
    
    for img_path in sampled:
        # Extract HOG features
        features = extract_hand_features(img_path)
        
        if features is not None:
            data_list.append((img_path, features, class_idx))
        else:
            skipped += 1

print(f"\n✅ Loaded {len(data_list):,} samples with HOG features")
print(f"   Skipped {skipped} corrupted images")

# Train-test split
from sklearn.model_selection import train_test_split
train_data, test_data = train_test_split(
    data_list, test_size=0.15, random_state=42,
    stratify=[label for _, _, label in data_list]
)

print(f"   Train: {len(train_data):,}")
print(f"   Test: {len(test_data):,}")

# Create datasets
train_dataset = ASLHybridDataset(train_data, train_transform)
test_dataset = ASLHybridDataset(test_data, test_transform)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Initialize model
print("\n🏗️ Building hybrid model...")
model = HybridModel(num_classes=len(CLASSES))
model = model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

print(f"\n🔥 Training for {EPOCHS} epochs...")
print("="*60)

best_acc = 0.0
patience_counter = 0
max_patience = 5

for epoch in range(EPOCHS):
    # Training
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for images, hog_features, labels_batch in pbar:
        images = images.to(device)
        hog_features = hog_features.to(device)
        labels_batch = labels_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(images, hog_features)
        loss = criterion(outputs, labels_batch)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels_batch.size(0)
        correct += predicted.eq(labels_batch).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/total:.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    train_acc = 100. * correct / total
    
    # Validation
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, hog_features, labels_batch in test_loader:
            images = images.to(device)
            hog_features = hog_features.to(device)
            labels_batch = labels_batch.to(device)
            
            outputs = model(images, hog_features)
            _, predicted = outputs.max(1)
            test_total += labels_batch.size(0)
            test_correct += predicted.eq(labels_batch).sum().item()
    
    test_acc = 100. * test_correct / test_total
    
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"   Train: Loss={running_loss/total:.4f}, Acc={train_acc:.2f}%")
    print(f"   Test:  Acc={test_acc:.2f}%")
    
    # Learning rate scheduling
    scheduler.step(test_acc)
    
    # Save best model
    if test_acc > best_acc:
        best_acc = test_acc
        patience_counter = 0
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_acc': train_acc,
            'test_acc': test_acc,
            'architecture': 'hybrid_resnet18_hog',
            'num_classes': len(CLASSES)
        }, os.path.join(CHECKPOINT_DIR, 'hybrid_model.pth'))
        
        print(f"   ✅ Best model saved! (Test Acc: {test_acc:.2f}%)")
    else:
        patience_counter += 1
        print(f"   No improvement ({patience_counter}/{max_patience})")
    
    # Early stopping
    if patience_counter >= max_patience:
        print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs")
        break
    
    print("-" * 60)

print("\n" + "="*60)
print("🏆 TRAINING COMPLETE")
print("="*60)
print(f"   Best Test Accuracy: {best_acc:.2f}%")
print(f"   Model saved to: {CHECKPOINT_DIR}/hybrid_model.pth")
print("="*60)

# Test on sample images
print("\n🎯 Testing on random samples...")

model.eval()
test_indices = random.sample(range(len(test_data)), min(20, len(test_data)))

correct_predictions = 0
for idx in test_indices:
    img_path, hog_features, true_label = test_data[idx]
    
    # Prepare data
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    image = test_transform(image).unsqueeze(0).to(device)
    hog_tensor = torch.tensor(hog_features, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image, hog_tensor)
        prob = torch.softmax(output, dim=1)
        confidence, pred = torch.max(prob, 1)
        
        pred_label = CLASSES[pred.item()]
        true_label_name = CLASSES[true_label]
        conf = confidence.item()
        
        match = "✅" if pred.item() == true_label else "❌"
        print(f"{match} Pred: {pred_label:8s} ({conf*100:5.1f}%) | True: {true_label_name}")
        
        if pred.item() == true_label:
            correct_predictions += 1

sample_acc = 100. * correct_predictions / len(test_indices)
print(f"\n📊 Sample Test Accuracy: {sample_acc:.1f}% ({correct_predictions}/{len(test_indices)})")

print("\n✅ Ready to use! Run: python main_hybrid.py")
