import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import os
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from collections import defaultdict
import time

print("🧪 STRESS TESTING ASL MODEL")
print("="*70)

DATASET_PATH = r'C:/Users/kaiva/Desktop/asl-recognition-web/dataset/asl_alphabet_train'
CHECKPOINT_PATH = '../checkpoints/hybrid_model.pth'
TEST_SAMPLES = 100  # Samples per class (2900 total)

CLASSES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
           'del', 'nothing', 'space']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"📱 Device: {device}\n")

# Model architecture
class HybridModel(nn.Module):
    def __init__(self, num_classes=29, hog_feature_size=8100):
        super(HybridModel, self).__init__()
        resnet = models.resnet18(weights='IMAGENET1K_V1')
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-1])
        for param in list(self.resnet_features.parameters())[:-20]:
            param.requires_grad = False
        self.hog_fc = nn.Sequential(
            nn.Linear(hog_feature_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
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
        img_features = self.resnet_features(image)
        img_features = img_features.view(img_features.size(0), -1)
        hog_feat = self.hog_fc(hog_features)
        combined = torch.cat([img_features, hog_feat], dim=1)
        return self.fusion(combined)

def extract_hog_features(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128))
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

# Load model
print("🔧 Loading model...")
model = HybridModel(num_classes=len(CLASSES))
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()
print("✅ Model loaded!\n")

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Collect test images
print(f"📂 Collecting {TEST_SAMPLES} samples per class...")
test_data = []
for class_idx, class_name in enumerate(CLASSES):
    class_path = os.path.join(DATASET_PATH, class_name)
    if not os.path.exists(class_path):
        continue
    imgs = [os.path.join(class_path, f) for f in os.listdir(class_path) if f.lower().endswith('.jpg')]
    sampled = random.sample(imgs, min(TEST_SAMPLES, len(imgs)))
    for img_path in sampled:
        test_data.append((img_path, class_idx, class_name))

print(f"✅ Collected {len(test_data)} test images\n")

# Run predictions
print("🚀 Running stress test...")
predictions = []
true_labels = []
confidences = []
inference_times = []
per_class_results = defaultdict(lambda: {'correct': 0, 'total': 0, 'confidences': [], 'errors': []})

for img_path, true_idx, true_label in tqdm(test_data, desc="Testing"):
    try:
        # Load image
        image = cv2.imread(img_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Extract HOG
        hog_features = extract_hog_features(image_rgb)
        if hog_features is None:
            continue
        
        # Transform
        img_tensor = transform(Image.fromarray(image_rgb)).unsqueeze(0).to(device)
        hog_tensor = torch.tensor(hog_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Predict with timing
        start_time = time.time()
        with torch.no_grad():
            outputs = model(img_tensor, hog_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probs, 1)
        inference_time = (time.time() - start_time) * 1000  # ms
        
        pred_idx = pred_idx.item()
        confidence = confidence.item()
        
        predictions.append(pred_idx)
        true_labels.append(true_idx)
        confidences.append(confidence)
        inference_times.append(inference_time)
        
        # Track per-class results
        per_class_results[true_label]['total'] += 1
        per_class_results[true_label]['confidences'].append(confidence)
        
        if pred_idx == true_idx:
            per_class_results[true_label]['correct'] += 1
        else:
            per_class_results[true_label]['errors'].append({
                'predicted': CLASSES[pred_idx],
                'confidence': confidence
            })
    
    except Exception as e:
        continue

print("\n" + "="*70)
print("📊 RESULTS")
print("="*70)

# Overall metrics
overall_acc = 100 * sum([1 for p, t in zip(predictions, true_labels) if p == t]) / len(predictions)
avg_confidence = np.mean(confidences) * 100
avg_inference = np.mean(inference_times)

print(f"\n🎯 OVERALL PERFORMANCE")
print(f"   Accuracy: {overall_acc:.2f}%")
print(f"   Avg Confidence: {avg_confidence:.2f}%")
print(f"   Avg Inference Time: {avg_inference:.2f}ms")
print(f"   Total Predictions: {len(predictions)}")

# Per-class accuracy
print(f"\n📈 PER-CLASS ACCURACY")
print("-" * 70)
per_class_acc = []
for class_name in CLASSES:
    results = per_class_results[class_name]
    if results['total'] > 0:
        acc = 100 * results['correct'] / results['total']
        avg_conf = np.mean(results['confidences']) * 100 if results['confidences'] else 0
        per_class_acc.append(acc)
        status = "✅" if acc >= 95 else "⚠️" if acc >= 85 else "❌"
        print(f"{status} {class_name:8s}: {acc:6.2f}% (Conf: {avg_conf:5.1f}%) [{results['correct']}/{results['total']}]")

# Find worst performing classes
print(f"\n⚠️ MOST CONFUSED CHARACTERS (Bottom 5)")
print("-" * 70)
worst_classes = sorted(per_class_results.items(), 
                      key=lambda x: x[1]['correct']/x[1]['total'] if x[1]['total'] > 0 else 1)[:5]

for class_name, results in worst_classes:
    if results['total'] > 0:
        acc = 100 * results['correct'] / results['total']
        print(f"\n❌ {class_name} ({acc:.1f}% accurate)")
        
        # Show most common misclassifications
        if results['errors']:
            error_counts = defaultdict(int)
            for err in results['errors']:
                error_counts[err['predicted']] += 1
            
            print("   Most confused with:")
            for pred, count in sorted(error_counts.items(), key=lambda x: -x[1])[:3]:
                print(f"      → {pred} ({count} times)")

# Confidence distribution
print(f"\n📊 CONFIDENCE DISTRIBUTION")
print("-" * 70)
high_conf = sum(1 for c in confidences if c >= 0.9)
med_conf = sum(1 for c in confidences if 0.7 <= c < 0.9)
low_conf = sum(1 for c in confidences if c < 0.7)

print(f"   High (≥90%):  {high_conf:4d} ({100*high_conf/len(confidences):5.1f}%)")
print(f"   Medium (70-90%): {med_conf:4d} ({100*med_conf/len(confidences):5.1f}%)")
print(f"   Low (<70%):   {low_conf:4d} ({100*low_conf/len(confidences):5.1f}%)")

# Generate visualizations
print(f"\n📉 Generating visualizations...")

# 1. Confusion Matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASSES, yticklabels=CLASSES, 
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - ASL Recognition', fontsize=16, fontweight='bold')
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('True', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: confusion_matrix.png")

# 2. Per-Class Accuracy Bar Chart
plt.figure(figsize=(14, 6))
class_names_sorted = sorted(CLASSES)
accuracies_sorted = []
for cn in class_names_sorted:
    results = per_class_results[cn]
    if results['total'] > 0:
        accuracies_sorted.append(100 * results['correct'] / results['total'])
    else:
        accuracies_sorted.append(0)

colors = ['#4caf50' if acc >= 95 else '#ff9800' if acc >= 85 else '#f44336' for acc in accuracies_sorted]
plt.bar(range(len(class_names_sorted)), accuracies_sorted, color=colors, edgecolor='black')
plt.axhline(y=90, color='r', linestyle='--', label='90% Threshold', linewidth=2)
plt.xlabel('ASL Character', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
plt.title('Per-Character Accuracy', fontsize=16, fontweight='bold')
plt.xticks(range(len(class_names_sorted)), class_names_sorted, rotation=0)
plt.ylim(0, 105)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('per_class_accuracy.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: per_class_accuracy.png")

# 3. Confidence Distribution
plt.figure(figsize=(10, 6))
plt.hist(confidences, bins=50, color='#2196f3', edgecolor='black', alpha=0.7)
plt.axvline(x=0.9, color='g', linestyle='--', label='Auto-add Threshold (90%)', linewidth=2)
plt.xlabel('Confidence', fontsize=12, fontweight='bold')
plt.ylabel('Frequency', fontsize=12, fontweight='bold')
plt.title('Confidence Score Distribution', fontsize=16, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('confidence_distribution.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: confidence_distribution.png")

# 4. Inference Time Distribution
plt.figure(figsize=(10, 6))
plt.hist(inference_times, bins=50, color='#9c27b0', edgecolor='black', alpha=0.7)
plt.axvline(x=np.mean(inference_times), color='r', linestyle='--', 
            label=f'Mean: {np.mean(inference_times):.1f}ms', linewidth=2)
plt.xlabel('Inference Time (ms)', fontsize=12, fontweight='bold')
plt.ylabel('Frequency', fontsize=12, fontweight='bold')
plt.title('Inference Speed Distribution', fontsize=16, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('inference_time.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: inference_time.png")

# Save detailed report
print(f"\n📄 Generating detailed report...")
report = classification_report(true_labels, predictions, target_names=CLASSES, digits=4)
with open('classification_report.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("ASL RECOGNITION MODEL - DETAILED PERFORMANCE REPORT\n")
    f.write("="*70 + "\n\n")
    f.write(f"Overall Accuracy: {overall_acc:.2f}%\n")
    f.write(f"Average Confidence: {avg_confidence:.2f}%\n")
    f.write(f"Average Inference Time: {avg_inference:.2f}ms\n")
    f.write(f"Total Test Samples: {len(predictions)}\n\n")
    f.write(report)
print("   ✅ Saved: classification_report.txt")

print("\n" + "="*70)
print("✅ STRESS TEST COMPLETE!")
print("="*70)
print("\nGenerated files:")
print("   📊 confusion_matrix.png")
print("   📈 per_class_accuracy.png")
print("   📉 confidence_distribution.png")
print("   ⏱️  inference_time.png")
print("   📄 classification_report.txt")
print("\n🎯 Check these files for detailed analysis!")
