# 🫁 Glass Box Quantum Radiologist

> **Hybrid Classical-Quantum Machine Learning for Pneumonia Detection with Full Explainability**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PennyLane](https://img.shields.io/badge/PennyLane-Quantum%20ML-blueviolet?logo=data:image/png;base64,iVBORw0KGgo=)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Latest-F7931E?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 What is this project?

The **Glass Box Quantum Radiologist** is a hybrid classical-quantum machine learning system that detects **Pneumonia from Chest X-Ray images**.

Unlike typical "black box" deep learning models that just output a prediction with no explanation, this system shows **exactly which quantum features contributed** to each decision — making it fully transparent and interpretable.

> 🔍 **"Glass Box"** = You can look inside and see *why* the model said Pneumonia or Normal.

---

## 🧠 How it Works

```
Chest X-Ray Image (224×224×3)
        │
        ▼
┌───────────────────────┐
│  Pretrained ResNet50  │  ← Feature extraction (ImageNet weights)
│  + Global Avg Pooling │  ← 224×224×3 → 2048 features
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│         PCA           │  ← Dimensionality reduction
│   2048 → 4 components │  ← Keeps most discriminative directions
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│    MinMax Scaling     │  ← Scale to [-1, +1] for quantum encoding
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│    ZZFeatureMap       │  ← Encode data into quantum state
│  (Quantum Encoding)   │  ← Hadamard + RZ + ZZ interactions
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│ StronglyEntangling    │  ← Variational quantum learning
│      Layers           │  ← 72 trainable quantum parameters
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Classical Layer      │  ← Weighted sum of 4 qubit outputs
│  + Sigmoid            │  ← Final probability in (0, 1)
└───────────────────────┘
        │
        ▼
  Normal / Pneumonia  +  Glass Box Explanation 🔍
```

---

## 💎 The Glass Box — Explainability

For every prediction, the model computes how much each quantum feature contributed to the decision:

```
contribution[i] = classical_weight[i] × quantum_output[i]

  contribution > 0  →  pushes towards Pneumonia  🔴
  contribution < 0  →  pushes towards Normal      🔵
  |contribution|    →  strength of influence
```

The output is a **3-panel visualisation**:

| Panel | Shows |
|-------|-------|
| 🫁 X-Ray Image | The original chest X-ray |
| 🎯 Prediction | Diagnosis + confidence % |
| 📊 Bar Chart | Each quantum feature's contribution |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **74%** |
| Pneumonia Recall | **85%** |
| Pneumonia F1-Score | **80%** |
| Normal Recall | 56% |
| Total Trainable Params | 76 |
| Qubits | 4 |

> 🏥 **Pneumonia Recall (85%)** is the critical medical metric — out of 390 real Pneumonia cases, 332 were correctly identified. Missing a Pneumonia case is far more dangerous than a false alarm.

---

## 🗂️ Dataset

**Chest X-Ray Pneumonia** — [Kaggle (Paul Mooney)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Split | Total | Normal | Pneumonia |
|-------|-------|--------|-----------|
| Train | 5,216 | 1,341 | 3,875 |
| Val   | 16    | 8     | 8 |
| Test  | 624   | 234   | 390 |

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)
1. Open `Glass_Box_Quantum_Radiologist_GitHub.ipynb` in Google Colab
2. Run all cells in order
3. Upload your X-ray image when prompted

### Option 2 — Local Setup

**1. Clone the repository**
```bash
git clone https://github.com/your-username/glass-box-quantum-radiologist.git
cd glass-box-quantum-radiologist
```

**2. Install dependencies**
```bash
pip install tensorflow pennylane scikit-learn matplotlib pillow kagglehub
```

**3. Run the notebook**
```bash
jupyter notebook Glass_Box_Quantum_Radiologist_GitHub.ipynb
```

---

## 📦 Requirements

```
tensorflow >= 2.10
pennylane >= 0.35
scikit-learn >= 1.0
matplotlib >= 3.5
Pillow >= 9.0
kagglehub
numpy
```

---

## 🔬 Technical Details

### Why Pretrained ResNet50?
Random weights produce meaningless features — garbage in, garbage out. Pretrained ImageNet weights encode rich visual knowledge (edges, textures, shapes) that transfers effectively to medical imaging.

### Why ZZFeatureMap over AngleEmbedding?
ZZFeatureMap encodes cross-feature correlations through ZZ interactions, producing circuit outputs in range **-0.41 to +0.30** vs only **-0.17 to +0.17** with simple AngleEmbedding — a significantly stronger learning signal.

### What is the Barren Plateau Problem?
A known quantum ML issue where gradients vanish to near zero during training (loss stuck at ln(2) ≈ 0.6932). Addressed by:
- ZZFeatureMap encoding for stronger signals
- Normal(0, π/4) weight initialization instead of Uniform(0, 2π)
- Classical layer on top of quantum outputs

### Why 4 Qubits?
4 qubits matches the 4 PCA components. Each qubit encodes one compressed feature from the X-ray. The 4-qubit system operates in a 2⁴ = 16-dimensional quantum state space.

---

## 📁 Project Structure

```
glass-box-quantum-radiologist/
│
├── Glass_Box_Quantum_Radiologist_GitHub.ipynb   # Main notebook
├── README.md                                     # This file
└── requirements.txt                              # Dependencies
```

---

## ⚛️ NISQ Era Context

We are in the **Noisy Intermediate-Scale Quantum (NISQ)** era — quantum computers have limited qubits and suffer from noise. This project:
- Runs on a **quantum simulator** (PennyLane `default.qubit`)
- Achieves **74% accuracy** vs ~95% for classical ResNet
- Prioritises **explainability** over raw accuracy
- Lays groundwork for future real quantum hardware deployment

---

## 🔗 References

- [PennyLane — Quantum ML Framework](https://pennylane.ai/qml/)
- [Chest X-Ray Dataset — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [ResNet50 — Keras Applications](https://keras.io/api/applications/resnet/)
- [Variational Quantum Classifiers — Schuld et al. (2018)](https://arxiv.org/abs/1804.00633)
- [Barren Plateaus in QNNs — McClean et al. (2018)](https://arxiv.org/abs/1803.11173)
- [ZZFeatureMap — Havlíček et al. (2019)](https://arxiv.org/abs/1804.11326)

---

## 👨‍💻 Author

Built as part of a quantum machine learning research project exploring hybrid classical-quantum approaches for medical image classification with explainability.

---

*Built with ❤️ using PennyLane + TensorFlow | Hybrid Quantum-Classical ML*
