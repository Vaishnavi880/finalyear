import cv2
import os
from time import time
from tkinter import messagebox


def main_app(name, timeout=5):
    cascade_path = os.path.join("data", "haarcascade_frontalface_default.xml")
    classifier_path = os.path.join("data", "classifiers", f"{name}_classifier.xml")

    face_cascade = cv2.CascadeClassifier(cascade_path)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(classifier_path)

    cap = cv2.VideoCapture(0)
    pred = False
    start_time = time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                id_, confidence = recognizer.predict(roi_gray)
                confidence = 100 - int(confidence)

                if confidence > 50:
                    pred = True
                    text = 'Recognized: ' + name.upper()
                    color = (0, 255, 0)
                else:
                    pred = False
                    text = "Unknown Face"
                    color = (0, 0, 255)

                frame = cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                frame = cv2.putText(frame, text, (x, y - 4),
                                    cv2.FONT_HERSHEY_PLAIN, 1, color, 1, cv2.LINE_AA)

            elapsed = time() - start_time
            remaining = max(0, int(timeout - elapsed))
            cv2.putText(frame, f"Time left: {remaining}s", (10, 25),
                        cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 0), 1, cv2.LINE_AA)

            cv2.imshow("Face Recognition", frame)

            if elapsed >= timeout:
                break

            if cv2.waitKey(20) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if pred:
        messagebox.showinfo('Check-In Successful', f'Welcome, {name}!')
    else:
        messagebox.showerror('Access Denied', 'Face not recognised. Please try again.')
