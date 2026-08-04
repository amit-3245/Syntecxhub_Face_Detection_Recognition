import os
import pickle
import cv2


def create_directory(path):
    """
    Create directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)


def save_encodings(encodings, names, file_path="encodings/face_encodings.pkl"):
    """
    Save face encodings to a pickle file.
    """
    create_directory(os.path.dirname(file_path))

    data = {
        "encodings": encodings,
        "names": names
    }

    with open(file_path, "wb") as f:
        pickle.dump(data, f)


def load_encodings(file_path="encodings/face_encodings.pkl"):
    """
    Load saved face encodings.
    """
    if not os.path.exists(file_path):
        return [], []

    with open(file_path, "rb") as f:
        data = pickle.load(f)

    return data["encodings"], data["names"]


def draw_face_box(frame, top, right, bottom, left, name, color=(0, 255, 0)):
    """
    Draw bounding box and label around detected face.
    """

    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    cv2.rectangle(
        frame,
        (left, bottom - 30),
        (right, bottom),
        color,
        cv2.FILLED
    )

    cv2.putText(
        frame,
        name,
        (left + 6, bottom - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


def resize_frame(frame, scale=0.25):
    """
    Resize frame for faster face recognition.
    """
    return cv2.resize(frame, (0, 0), fx=scale, fy=scale)


def bgr_to_rgb(frame):
    """
    Convert OpenCV BGR image to RGB.
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def scale_coordinates(face_location, scale=4):
    """
    Convert coordinates back to original frame size.
    """
    top, right, bottom, left = face_location
    return (
        top * scale,
        right * scale,
        bottom * scale,
        left * scale
    )


def put_fps(frame, fps):
    """
    Display FPS on screen.
    """
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


def is_webcam_open(camera):
    """
    Check whether webcam is opened successfully.
    """
    return camera.isOpened()