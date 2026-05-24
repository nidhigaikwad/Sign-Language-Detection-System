import cv2
import os

label = "Thanks"
folder = f"dataset/{label}"

if not os.path.exists(folder):
    os.makedirs(folder)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()

    cv2.imshow("Collecting Data", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        img_name = f"{folder}/{count}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Saved {img_name}")
        count += 1

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()