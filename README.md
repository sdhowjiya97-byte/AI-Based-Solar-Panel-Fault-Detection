
# ☀️ AI-Based Solar Panel Fault Detection

An AI-powered system for detecting and classifying solar panel faults using thermal images and deep learning.

## 📌 Project Overview

Solar panel defects can reduce energy efficiency and increase maintenance costs. This project uses deep learning to identify faults from thermal images, helping automate solar panel inspection.

The system uses a ResNet-18 model trained on the PVF-10 thermal image dataset.

## 📸 Application Screenshot

### SolarGuard AI Dashboard

![SolarGuard AI Dashboard](dashboard.webp)

## ✨ Key Features

- Thermal image-based fault detection
- Deep learning-based classification
- Interactive web interface
- Image upload and prediction
- Fault classification across 10 categories
- REST API integration

## 🛠️ Technology Stack

### Frontend
- React.js
- Vite
- JavaScript
- HTML & CSS

### Backend
- Python
- FastAPI
- Uvicorn

### Artificial Intelligence
- Deep Learning
- ResNet-18
- Thermal Image Classification

## 📊 Model Performance

| Evaluation Metric | Result |
|-------------------|--------|
| Accuracy | 92.60% |
| Precision | 92.95% |
| Recall | 92.60% |
| F1-Score | 92.65% |

## 🧠 Model Architecture

- Model: ResNet-18
- Dataset: PVF-10
- Input Image Size: 112 × 112
- Number of Classes: 10
- Task: Image Classification

## ⚙️ System Workflow

1. User uploads a thermal image.
2. The system preprocesses the image.
3. The trained deep learning model analyzes the image.
4. The model predicts the fault category.
5. The prediction result is displayed on the web interface.

## 🎯 Project Objectives

- Automate solar panel fault identification.
- Reduce manual inspection efforts.
- Support predictive maintenance.
- Improve solar energy system reliability.

## 🚀 Future Improvements

- Real-time thermal image processing
- Support for additional fault categories
- Integration with thermal cameras
- Cloud-based deployment
- Model explainability using Grad-CAM

## 🔬 Research Publication

This project is associated with the research work:

**AI-Based Solar Panel Fault Detection Using Thermal Images**

## 🎓 Academic Project

Developed as part of a B.Tech Computer Science and Engineering project, specializing in Artificial Intelligence and Machine Learning.

## 📄 License

License information will be updated.

## ⭐ Support

If you find this project useful, consider giving it a star.
