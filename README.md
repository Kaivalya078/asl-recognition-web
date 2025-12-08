# 🤟 ASL Recognition System - Real-Time Sign Language Translator

![ASL Recognition Demo](https://img.shields.io/badge/Accuracy-99.17%25-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![React](https://img.shields.io/badge/React-18.0+-61DAFB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C)
![Deployment Status](https://img.shields.io/badge/Deployment-Live-success)
![Backend](https://img.shields.io/badge/Backend-Render-46E3B7)
![Frontend](https://img.shields.io/badge/Frontend-Vercel-000000)


A high-performance real-time American Sign Language (ASL) recognition system using deep learning. Achieves **99.17% accuracy** with **4.3ms inference time** on 29 ASL classes (A-Z + del, nothing, space).

## 🎯 Key Features

- ✅ **99.17% Accuracy** - State-of-the-art performance on ASL alphabet recognition
- ⚡ **4.3ms Inference** - Real-time predictions (232 FPS capable)
- 🎥 **Live Webcam** - Instant sign language translation through browser
- 🧠 **Hybrid Architecture** - ResNet18 + HOG features for robust recognition
- 🎨 **Modern UI** - Clean, responsive React interface
- 🔄 **Auto-translation** - Words auto-complete at 90%+ confidence

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Overall Accuracy | 99.17% |
| Average Confidence | 99.65% |
| Inference Speed | 4.3ms |
| Test Samples | 2,900 |
| Classes | 29 (A-Z, del, nothing, space) |

### Per-Character Performance
- **Perfect (100%)**: C, O, P, Q, del, nothing, space
- **Near-Perfect (99%)**: A, B, D, E, F, G, H, I, J, K, L, M, N, Y, Z
- **Excellent (97%+)**: R, S, T, U, V, W, X

## 🏗️ Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   React     │◄────►│   FastAPI    │◄────►│  PyTorch    │
│  Frontend   │ HTTP │   Backend    │      │    Model    │
└─────────────┘      └──────────────┘      └─────────────┘
     ↑                                             ↑
     │                                             │
  Webcam                                    ResNet18 + HOG
```

**Model Architecture:**
- **Base**: ResNet18 (pretrained on ImageNet)
- **Enhancement**: HOG (Histogram of Oriented Gradients) features
- **Input**: 224x224 RGB images
- **Output**: 29-class softmax predictions
- **Training**: Fine-tuned on 87,000 ASL images

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Node.js 14+
- Webcam-enabled device

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Kaivalya078/asl-recognition-web.git
cd asl-recognition-web
```

2. **Setup Backend**
```bash
cd backend
pip install -r requirements.txt
```

3. **Setup Frontend**
```bash
cd ../frontend
npm install
```

### Running the Application

**Terminal 1 - Backend:**
```bash
cd backend
python main_hybrid_hog.py
# Backend runs on http://localhost:8000
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm start
# Frontend runs on http://localhost:3000
```

Navigate to `http://localhost:3000` and allow webcam access!

## 📁 Project Structure

```
asl-recognition-web/
├── backend/
│   ├── main_hybrid_hog.py          # Production FastAPI backend
│   ├── train_hybrid.py             # Model training script
│   ├── test_model_performance.py   # Performance evaluation
│   └── requirements.txt            # Python dependencies
│
├── frontend/
│   ├── public/                     # Static assets
│   ├── src/
│   │   ├── App.js                 # Main React component
│   │   └── App.css                # Styling
│   └── package.json               # Node dependencies
│
├── checkpoints/
│   └── hybrid_model.pth           # Trained model (99.17% accuracy)
│
└── README.md
```

## 🔧 Training Your Own Model

```bash
cd backend
python train_hybrid.py --epochs 20 --batch-size 32 --lr 0.001
```

**Training Configuration:**
- Dataset: ASL Alphabet (87,000 images)
- Optimizer: Adam
- Learning Rate: 0.001 with ReduceLROnPlateau
- Data Augmentation: Rotation, flips, color jitter
- Early Stopping: Patience=5 epochs

## 📈 Model Evaluation

Run comprehensive performance tests:

```bash
cd backend
python test_model_performance.py
```

Generates:
- Confusion matrix
- Per-class accuracy
- Confidence distribution
- Inference time analysis
- Classification report

## 🌐 Deployment

### Backend (Render/Railway)

**Deploy on Render:**
1. Connect GitHub repository
2. Select `backend` as root directory
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main_hybrid_hog:app --host 0.0.0.0 --port $PORT`

**Deploy on Railway:**
1. Import from GitHub
2. Set root directory: `backend`
3. Add start command: `uvicorn main_hybrid_hog:app --host 0.0.0.0 --port $PORT`

### Frontend (Vercel/Netlify)

**Deploy on Vercel:**
1. Import GitHub repository
2. Set root directory: `frontend`
3. Build command: `npm run build`
4. Output directory: `build`

**Deploy on Netlify:**
1. Connect repository
2. Base directory: `frontend`
3. Build command: `npm run build`
4. Publish directory: `build`

## 🛠️ Technologies

**Backend:**
- FastAPI
- PyTorch
- OpenCV
- scikit-image (HOG)
- Uvicorn

**Frontend:**
- React 18
- Axios
- Modern CSS

**ML/AI:**
- ResNet18 (Transfer Learning)
- HOG Feature Extraction
- Data Augmentation

## 📊 Dataset

- **Source**: Kaggle ASL Alphabet Dataset
- **Images**: 87,000 (3,000 per class)
- **Classes**: 29 (A-Z, del, nothing, space)
- **Resolution**: 200x200 (resized to 224x224)
- **Split**: 80% train, 20% validation

## 🎓 Model Details

### Hybrid Architecture Benefits
1. **ResNet18**: Deep spatial features, pre-trained on ImageNet
2. **HOG Features**: Edge orientation histograms, robust to lighting
3. **Concatenation**: Combined features improve generalization

### Training Tricks
- Transfer learning from ImageNet
- Progressive unfreezing
- Learning rate scheduling
- Heavy data augmentation
- Class balancing

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- Dataset: [Kaggle ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- ResNet18: [PyTorch Model Zoo](https://pytorch.org/vision/stable/models.html)
- Inspiration: Making technology accessible for the deaf community

## 📧 Contact

For questions or collaboration:
- GitHub: [@Kaivalya078](https://github.com/Kaivalya078)
- Email: kaivalya.patel2004@gmail.com

---

**Built with ❤️ for accessibility**
