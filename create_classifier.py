import numpy as np
from PIL import Image
import os
import cv2


def train_classifer(name):
    path = os.path.join(os.getcwd(), "data", name)

    faces = []
    ids = []
    pictures = []

    for root, dirs, files in os.walk(path):
        pictures = files

    for pic in pictures:
        imgpath = os.path.join(path, pic)
        try:
            img = Image.open(imgpath).convert('L')
            imageNp = np.array(img, 'uint8')
            id = int(pic.split(name)[0])
            faces.append(imageNp)
            ids.append(id)
        except Exception:
            pass  # skip unreadable files

    if not faces:
        raise ValueError(f"No training images found for '{name}'")

    ids = np.array(ids)

    clf = cv2.face.LBPHFaceRecognizer_create()
    clf.train(faces, ids)

    classifiers_dir = os.path.join("data", "classifiers")
    os.makedirs(classifiers_dir, exist_ok=True)
    clf.write(os.path.join(classifiers_dir, name + "_classifier.xml"))
