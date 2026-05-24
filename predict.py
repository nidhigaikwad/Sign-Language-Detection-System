import cv2
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model(
    "model/sign_language_model.h5"
)

labels = ['A', 'B', 'C','Hello', 'Thanks']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    img = cv2.resize(frame, (64,64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    label = labels[np.argmax(prediction)]

    cv2.putText(frame, label,
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    cv2.imshow("Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()