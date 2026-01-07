from mtcnn import MTCNN
from mtcnn.utils.images import load_image
import numpy as np
from mtcnn.utils.plotting import plot
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf

# def load_image(img:str):
#     image = load_image(img)
#     return image
mtcnn = MTCNN(device="GPU:0")  # Initialize once, not per frame

def detect_face(image):
    try:
        result = mtcnn.detect_faces(image, threshold_onet=0.85)
        
        # Check if any faces were detected
        if not result or len(result) == 0:
            return []  # or return None based on your needs
        
        return result
        
    except ValueError as e:
        # Handle the empty output error gracefully
        print(f"No faces detected or face out of frame: {e}")
        return []
    except Exception as e:
        print(f"Error during face detection: {e}")
        return []


def blur_face(results,image):
    if not results:
        return 0
    for result in results:
        x1, y1, w, h = result["box"]

        x1 = max(0,x1)
        y1 = max(0,y1)
        
        padding = 0.25

        wp = int(w*padding)
        hp = int(h*padding)

        x1 -= wp
        w += wp+wp

        y1 -= hp
        h += hp+hp

        y2 = y1+h
        x2 = x1+w

        result["box"] = [x1, y1, w, h]

        roi = image[y1:y2, x1:x2]
        cx = w // 2
        cy = h // 2
        center = (cx, cy)


        axis_x = int(0.45 * w)
        axis_y = int(0.55 * h)
        axes = (axis_x, axis_y)

        if roi.shape[0] < h:
            h = roi.shape[0]
        
        if roi.shape[1] < w:
            w = roi.shape[1]

        mask = np.zeros((h, w))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        print(x1,x2,y1,y2)
        blurred = cv2.GaussianBlur(roi, (101,101),0)
        roi[mask == 255] = blurred[mask == 255]
    return image

frame_count = 0
skip_frames = 20  # Process every 3rd frame

if "__main__" == __name__:
    # image = cv2.imread("face.jpg")
    video = cv2.VideoCapture(0)
    while True:
        ret, image_copy = video.read()

        if ret:
            image = image_copy[:,:,::-1]
            # image = image / 255

        # plt.imshow(image)
        # plt.show()
        # image = load_image("face.jpg")
            if frame_count % skip_frames == 0:
                result = detect_face(image)
            if result:
                image = blur_face(result,image)
            cv2.imshow("Frame", image_copy)
                # plt.imshow(plot(image, result))
                # plt.show()
            k = cv2.waitKey(1)
            if k == ord('q'):
                break
