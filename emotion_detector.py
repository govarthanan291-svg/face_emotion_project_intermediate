import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Own model load pannu
model = load_model('best_model.h5')

# Emotion labels
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Camera start
cap = cv2.VideoCapture(0)
print("Camera started! Press 'q' to quit...")

frame_count = 0
emotion_label = "Detecting..."

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Face crop pannu
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        # Emotion predict pannu
        if frame_count % 5 == 0:
            prediction = model.predict(face, verbose=0)
            emotion_label = emotions[np.argmax(prediction)]

        # Face rectangle draw pannu
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    frame_count += 1
    cv2.imshow('Face Emotion Detector - Intermediate', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()