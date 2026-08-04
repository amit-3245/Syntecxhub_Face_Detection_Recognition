import cv2
import os

# Ask user name
person_name = input("Enter Person Name: ").strip()

save_path = os.path.join("dataset", person_name)
os.makedirs(save_path, exist_ok=True)

camera = cv2.VideoCapture(0)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0

print("\nPress 'q' to stop early.")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(100,100)
    )

    for (x,y,w,h) in faces:

        face = frame[y:y+h, x:x+w]

        count += 1

        filename = os.path.join(save_path, f"{count}.jpg")

        cv2.imwrite(filename, face)

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(
            frame,
            f"Images: {count}",
            (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    cv2.imshow("Register Face", frame)

    key = cv2.waitKey(1)

    if key == ord('q') or count >= 50:
        break

camera.release()
cv2.destroyAllWindows()

print(f"\n{count} images saved successfully.")