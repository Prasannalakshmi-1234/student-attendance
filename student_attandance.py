import cv2	
import numpy as np
import face_recognition
import os
from datetime import datetime
import csv
import openpyxl

# ----------- Parameters and Setup -----------
img_path = "images"
excel_file = "Attendance.xlsx"
now = datetime.now()
current_date = now.strftime("%d-%m-%y")

# ---------- Initialize Excel ---------------
if not os.path.exists(excel_file):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Name", "Date", "Time"])
    wb.save(excel_file)

# ---------- Load Known Faces ---------------
images = []
known_faces_names = []
known_faces_encodings = []

for filename in os.listdir(img_path):
    img = cv2.imread(f"{img_path}/{filename}")
    images.append(img)
    known_faces_names.append(os.path.splitext(filename)[0])

for img in images:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    enc = face_recognition.face_encodings(img_rgb)
    if enc:  # Some images may not contain a face
        known_faces_encodings.append(enc[0])
    else:
        known_faces_encodings.append(np.zeros((128,)))

# -------- Setup daily CSV -----------
csv_file = f"{current_date}.csv"
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["Name", "Time"])

# --------- Attendance Tracking -----------
students = set(known_faces_names)  # Using set for faster checks
attendance_marked = set()

video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    face_names = []

    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_faces_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_faces_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)

        name = "Unknown"
        if matches[best_match_index]:
            name = known_faces_names[best_match_index]

        face_names.append(name)

        # Mark attendance if recognized and not already marked
        if name != "Unknown" and name in students and name not in attendance_marked:
            current_time = datetime.now().strftime("%H:%M:%S")
            attendance_marked.add(name)

            # Write to CSV
            with open(csv_file, "a", newline="") as f_csv:
                writer = csv.writer(f_csv)
                writer.writerow([name, current_time])

            # Write to Excel
            wb = openpyxl.load_workbook(excel_file)
            ws = wb.active
            ws.append([name, current_date, current_time])
            wb.save(excel_file)

    # Display results on webcam window
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, name + " Present", (left, bottom + 25), font, 1, (255, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()

