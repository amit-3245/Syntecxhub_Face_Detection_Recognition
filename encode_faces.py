import os
import pickle
import face_recognition

# Dataset directory
DATASET_DIR = "dataset"

known_encodings = []
known_names = []

print("Encoding faces...")

# Loop through each person's folder
for person_name in os.listdir(DATASET_DIR):

    person_path = os.path.join(DATASET_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"Processing: {person_name}")

    # Read every image of that person
    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        image = face_recognition.load_image_file(image_path)

        # Detect face and generate encoding
        encodings = face_recognition.face_encodings(image)

        # Skip images without detectable faces
        if len(encodings) == 0:
            print(f"Skipped: {image_name} (No face found)")
            continue

        known_encodings.append(encodings[0])
        known_names.append(person_name)

# Create encodings folder
os.makedirs("encodings", exist_ok=True)

# Save encodings
data = {
    "encodings": known_encodings,
    "names": known_names
}

with open("encodings/face_encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("\nEncoding completed successfully!")
print(f"Total Encodings: {len(known_names)}")
print("Saved to encodings/face_encodings.pkl")