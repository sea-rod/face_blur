from mtcnn import MTCNN
from mtcnn.utils.images import load_image
import cv2
from mtcnn.utils.plotting import plot
import matplotlib.pyplot as plt

# Create a detector instance
detector = MTCNN(device="GPU:0")


video = cv2.VideoCapture(0)

while True:
    ret, img = video.read()
    if not ret:
        break
    img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Don't resize too small - use larger dimensions
    img = cv2.resize(img, (640, 480))
    # img = cv2.resize(img, (560,281))
    result = detector.detect_faces(img,box_format="xyxy")
    for res in result:
        x1, y1, x2, y2 = res["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0),2)
    cv2.imshow("Frame", img)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break



# Load an image
# image = load_image("face.jpg")

# img = cv2.resize(img, (500,281))

# print(image.shape)
# print(img.shape)
# print(type(image))
# print(type(img))

# # Detect faces in the image
# result = detector.detect_faces(image)

# # Display the result
# print(result)