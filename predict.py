import cv2
import tensorflow as tf
import numpy as np
import os

# Load trained model
model = tf.keras.models.load_model(
    "model/sign_language_model.h5"
)

# Automatically read folder names
labels = os.listdir("dataset")

print("Labels:", labels)

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    # Resize image
    img = cv2.resize(frame, (64,64))

    # Normalize image
    img = img / 255.0

    # Convert to batch format
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)

    # Get label
    label = labels[np.argmax(prediction)]

    # Show label on webcam
    cv2.putText(frame,
                label,
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    # Display webcam
    cv2.imshow("Prediction", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()