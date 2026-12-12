import cv2
import os
import numpy as np

def process_images(uploaded_files):

    os.makedirs("processed", exist_ok=True)

    for index, file in enumerate(uploaded_files):

        image_bytes = np.asarray(
            bytearray(file.getvalue()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            continue

        resized = cv2.resize(image, (800, 800))

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY
        )

        cv2.imwrite(
            f"processed/image_{index}.jpg",
            gray
        )

    return True