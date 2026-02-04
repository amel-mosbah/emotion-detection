import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D, GaussianNoise
)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
import argparse

# ===============================
# Classes (ORDRE KAGGLE)
# ===============================
classes = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

# ===============================
# Rebuild MODEL (SANS Flatten)
# ===============================
base_model = VGG16(
    input_shape=(48, 48, 3),
    include_top=False,
    weights="imagenet"
)

for layer in base_model.layers[:11]:
    layer.trainable = False

model = Sequential([
    base_model,
    BatchNormalization(),
    GaussianNoise(0.01),
    GlobalAveragePooling2D(),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),

    Dense(7, activation='softmax')
])

# ===============================
# LOAD WEIGHTS (IMPORTANT)
# ===============================
model.load_weights("model.h5")
print("✅ Weights loaded successfully")

# ===============================
# ARGUMENTS
# ===============================
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
args = ap.parse_args()

# ===============================
# WEBCAM MODE
# ===============================
if args.mode == "display":
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = face.reshape(1, 48, 48, 3)

            preds = model.predict(face, verbose=0)
            emotion = classes[np.argmax(preds)]

            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(frame, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()