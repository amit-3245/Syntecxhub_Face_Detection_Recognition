import cv2
import face_recognition
import pickle

# Load saved encodings
with open("encodings/face_encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

video = cv2.VideoCapture(0)

print("Starting Face Recognition...")
print("Press 'q' to exit.")

while True:

    ret, frame = video.read()

    if not ret:
        break

    # Resize for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small)

    # Generate encodings
    face_encodings = face_recognition.face_encodings(
        rgb_small,
        face_locations
    )

    for (top, right, bottom, left), face_encoding in zip(
        face_locations,
        face_encodings
    ):

        matches = face_recognition.compare_faces(
            known_encodings,
            face_encoding,
            tolerance=0.5
        )

        name = "Unknown"

        face_distances = face_recognition.face_distance(
            known_encodings,
            face_encoding
        )

        if len(face_distances) > 0:

            best_match = face_distances.argmin()

            if matches[best_match]:
                name = known_names[best_match]

        # Scale coordinates back
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw rectangle
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0,255,0),
            2
        )

        # Name background
        cv2.rectangle(
            frame,
            (left, bottom-35),
            (right, bottom),
            (0,255,0),
            cv2.FILLED
        )

        cv2.putText(
            frame,
            name,
            (left+6, bottom-6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,255),
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()