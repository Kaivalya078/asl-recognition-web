from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import cv2
import numpy as np
from typing import Optional
import base64
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import os

# Global variables
model = None
device = None
transform = None
label_map = None

CLASSES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
           'del', 'nothing', 'space']

class HybridModel(nn.Module):
    """Combines CNN features with HOG hand features"""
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
        output = self.fusion(combined)
        return output

def extract_hog_features(image_rgb):
    """Extract HOG features"""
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

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, device, transform, label_map
    
    try:
        print("\n🚀 Loading Hybrid Model (99.52% Accuracy!)")
        print("="*60)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📱 Device: {device}")
        
        model = HybridModel(num_classes=len(CLASSES))
        
        checkpoint_path = '../checkpoints/hybrid_model.pth'
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            test_acc = checkpoint.get('test_acc', 0)
            print(f"✅ Hybrid model loaded! (Test Acc: {test_acc:.2f}%)")
        else:
            print("❌ No hybrid model found!")
            raise FileNotFoundError("Run train_hybrid.py first!")
        
        model.to(device)
        model.eval()
        
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        label_map = {i: cls for i, cls in enumerate(CLASSES)}
        
        print(f"   Classes: {len(CLASSES)}")
        print("="*60)
        print("🎯 Backend ready!\n")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise
    
    yield

app = FastAPI(
    title="ASL Recognition - Hybrid 99.52%",
    version="14.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    landmarks_detected: bool
    message: Optional[str] = None
    annotated_image: Optional[str] = None
    landmark_confidence: Optional[float] = None

def process_image(image_bytes):
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return None, 0.0, False, None, None
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Extract HOG features
        hog_features = extract_hog_features(image_rgb)
        
        if hog_features is None:
            return "error", 0.0, False, None, None
        
        # Preprocess image
        img_tensor = transform(image_rgb)
        img_batch = img_tensor.unsqueeze(0).to(device)
        hog_tensor = torch.tensor(hog_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(img_batch, hog_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probabilities, 1)
            
            pred_idx = pred_idx.item()
            confidence = confidence.item()
            prediction = label_map[pred_idx]
        
        # Convert to base64 (no landmarks, just original image)
        _, buffer = cv2.imencode('.jpg', image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        print(f"✅ {prediction} ({confidence*100:.1f}%)")
        
        return prediction, confidence, False, image_base64, 0.0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, 0.0, False, None, None

@app.get("/")
async def root():
    return {
        "status": "running",
        "model": "Hybrid CNN + HOG (99.52%)",
        "device": str(device)
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        prediction, confidence, landmarks_detected, annotated_image, landmark_conf = process_image(contents)
        
        if prediction is None:
            return PredictionResponse(
                prediction="error",
                confidence=0.0,
                landmarks_detected=False,
                message="Failed",
                annotated_image=None,
                landmark_confidence=None
            )
        
        return PredictionResponse(
            prediction=prediction.upper(),
            confidence=confidence,
            landmarks_detected=False,
            message="Success",
            annotated_image=annotated_image,
            landmark_confidence=None
        )
        
    except Exception as e:
        return PredictionResponse(
            prediction="error",
            confidence=0.0,
            landmarks_detected=False,
            message=str(e),
            annotated_image=None,
            landmark_confidence=None
        )

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🤟 ASL - HYBRID MODEL (99.52% ACCURACY)")
    print("="*60)
    uvicorn.run("main_hybrid_hog:app", host="0.0.0.0", port=8000, reload=True)
