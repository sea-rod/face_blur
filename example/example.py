from mtcnn import MTCNN
from mtcnn.utils.images import load_image
from mtcnn.utils.plotting import plot
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
# img = cv2.VideoCapture(0)

# ret, frame = img.read()

# if ret:
#     cv2.imwrite("new.png",frame)
#     cv2.imshow("hello",frame)
#     cv2.waitKey(2000)
#     cv2.destroyAllWindows()

# img.release()




import numpy as np

def restore_for_display(image):
    """
    Converts an image produced by MTCNN's loader into a display-safe image.

    Expected input:
      - float32 image in range [0, 255]
      - or uint8 image in range [0, 255]

    Returns:
      - uint8 image in range [0, 255]
    """

    if isinstance(image, np.ndarray):
        if image.dtype in (np.float32, np.float64):
            # Clip just in case and cast
            image = np.clip(image, 0, 255).astype(np.uint8)
        elif image.dtype == np.uint8:
            pass  # already correct
        else:
            raise TypeError(f"Unsupported dtype: {image.dtype}")
    else:
        raise TypeError("Input must be a NumPy array")

    return image


# Load the image
import numpy as np
image = load_image("ss.png")
# cv2.imshow("First image", cv2.cvtColor(restore_for_display(image), cv2.COLOR_RGB2BGR)) # cv.imshow read the image as BGR instead of RGB and plt.gimshow read the image as RGB
# cv2.waitKey(5000)
# cv2.destroyAllWindows()
# plt.imshow(restore_for_display(image))
# plt.show()
# Initialize MTCNN detector
mtcnn = MTCNN(device="GPU:0")

# Detect faces and landmarks
result = mtcnn.detect_faces(image, threshold_onet=0.85)
print(result)
x1, y1, w, h = result[0]["box"]


padding = 0.35

wp = int(w*padding)
hp = int(h*padding)

x1 -= wp
w += wp+wp

y1 -= hp
h += hp+hp

y2 = y1+h
x2 = x1+w

result[0]["box"] = [x1, y1, w, h]

roi = image[y1:y2, x1:x2]
# blurred = cv2.GaussianBlur(roi, (51, 51), 0)
# image[y1:y2, x1:x2] = blurred

# small = cv2.resize(roi, (4,4))
# pixelated = cv2.resize(small, roi.shape[:2][::-1])
# image[y1:y2, x1:x2] = pixelated

import numpy as np

cx = w // 2
cy = h // 2
center = (cx, cy)

# print(w,h,roi.shape[:2])

axis_x = int(0.45 * w)
axis_y = int(0.55 * h)
axes = (axis_x, axis_y)


mask = np.zeros((h, w))
# # mask = np.zeros_like(roi[...,0]) # drop the last the dimension we need only 2d
# # print("zeros:",mask.shape,mask1.shape)
cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
blurred = cv2.GaussianBlur(roi, (101,101),0)
# print("masked",roi.shape,blurred.shape)
# roi[:,:,:] = blurred # here it blurs the entire square/rectangle
roi[mask == 255] = blurred[mask == 255] # fill only the ellipse that is filled by the masked varibale so the blur is a ellipse
# im = image.copy()
# im = im.astype(np.int8)
# cv2.imshow("last image",image)
# cv2.waitKey(2000)
# cv2.destroyAllWindows()

# Plot the results
if result:
    plt.imshow(plot(image, result))
    plt.show()
