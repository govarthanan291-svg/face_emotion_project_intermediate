# Face Emotion Recognition - Intermediate 😊😢😠😲

A real-time face emotion detection system trained on the FER2013 dataset using a custom CNN model.

## 🎯 About
This project detects human facial emotions in real-time using a webcam. Unlike the basic version which uses a pre-trained model, this version trains a custom CNN model from scratch using the FER2013 dataset.

## 🧠 Model Details
- Architecture: Custom CNN (Convolutional Neural Network)
- Dataset: FER2013 (35,887 images)
- Accuracy: ~61.9%
- Training: Google Colab (GPU)
- Epochs: 43 (Early Stopping)

## 😶 Emotions Detected
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## 🛠️ Technologies Used
- Python 3.10
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Google Colab (Training)

## 📦 Installation

### Clone the repository
git clone https://github.com/govarthanan291-svg/face_emotion_project_intermediate.git
cd face_emotion_project_intermediate

### Create conda environment
conda create -n emotion_env python=3.10
conda activate emotion_env

### Install dependencies
pip install -r requirements.txt

## 🚀 Usage
python3 emotion_detector.py
Press 'Q' to quit the camera window.

## 📊 Training Results
![Training Results](training_results.png)

## 📸 Demo
![Emotion Detection Demo](demo.png)

## 👨‍💻 Author
Govarthanan B
