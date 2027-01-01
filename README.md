
<div align="center">

# ☀️ SolarGuard AI

### AI-Based Solar Panel Fault Detection Using Thermal Images

An intelligent deep learning system for automated solar panel fault classification and maintenance support.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

![Accuracy](https://img.shields.io/badge/Accuracy-92.60%25-success?style=for-the-badge)
![Model](https://img.shields.io/badge/Model-ResNet--18-blueviolet?style=for-the-badge)

</div>

---

## 📸 Application Dashboard

![SolarGuard AI Dashboard](dashboard.webp)

---

## 📖 Project Overview

Solar panel faults can reduce energy efficiency and increase maintenance costs. SolarGuard AI uses deep learning to identify and classify faults from thermal images.

The system uses a ResNet-18 model trained on the PVF-10 dataset and provides an interactive web interface for image-based fault prediction.

## ✨ Key Features

- Thermal image upload and analysis
- AI-powered fault classification
- Interactive prediction dashboard
- Classification across 10 categories
- REST API integration
- Automated image preprocessing

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Frontend | React.js, Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, ResNet-18 |
| Dataset | PVF-10 |
| API Server | Uvicorn |

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 92.60% |
| Precision | 92.95% |
| Recall | 92.60% |
| F1-Score | 92.65% |

## 🧠 Model Configuration

| Parameter | Details |
|---|---|
| Architecture | ResNet-18 |
| Dataset | PVF-10 |
| Input Size | 112 × 112 |
| Classes | 10 |
| Task | Image Classification |

## ⚙️ System Workflow

```mermaid
flowchart LR
    A[Thermal Image] --> B[Preprocessing]
    B --> C[ResNet-18 Model]
    C --> D[Fault Classification]
    D --> E[Prediction Dashboard]
```

## 🎯 Project Objectives

- Automate solar panel fault detection.
- Reduce manual inspection efforts.
- Support predictive maintenance.
- Improve solar energy system reliability.

## 🚀 Future Enhancements

- Real-time thermal image analysis
- Thermal camera integration
- Cloud deployment
- Grad-CAM model explainability

## 🔬 Research Work

**AI-Based Solar Panel Fault Detection Using Thermal Images**

This project is associated with academic research in deep learning and photovoltaic fault detection.

## 🎓 Academic Information

Developed as a B.Tech Computer Science and Engineering project specializing in Artificial Intelligence and Machine Learning.

---

<div align="center">

**Built with Python, React and Deep Learning**

⭐ If you find this project useful, consider giving it a star!

</div>
