# **Face Detection using Haar Cascades with OpenCV and Matplotlib**

## **Developed By**

**Name:** Pooja V

**Register No:** 212225040302

---

# **Aim**

To write a Python program using OpenCV to perform the following image manipulations:

1. Extract ROI from an image.
2. Perform face detection using Haar Cascades in static images.
3. Perform eye detection in images.
4. Perform face detection with labels in real-time video from webcam.

---

# **Software Required**

- Anaconda - Python 3.7 or above
- OpenCV Library (`opencv-python`)
- Matplotlib Library (`matplotlib`)
- NumPy
- Jupyter Notebook / VS Code / PyCharm

---

# **Algorithm**

### **Step 1:**

Import the required libraries such as OpenCV, NumPy, Matplotlib, and OS.

### **Step 2:**

Load the input image using OpenCV.

### **Step 3: ROI Segmentation**

- Extract the Region of Interest (ROI) from the input image.
- Create a mask for the selected region.
- Display the segmented ROI.

### **Step 4: Edge Detection**

- Convert the image into grayscale.
- Apply Gaussian Blur to reduce noise.
- Detect edges using Canny Edge Detection.
- Find contours and draw bounding boxes.

### **Step 5: Object Detection**

- Load the MobileNet-SSD model.
- Detect objects from the image.
- Draw bounding boxes and labels for detected objects.

### **Step 6:**

Display the final output images.

---

# **Program**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# =========================
# PART 1: ROI SEGMENTATION
# =========================

image = cv2.imread('spider.png')

if image is None:
    print("Error: spider.png not found")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()


# Extract ROI
roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented = cv2.bitwise_and(image, mask)


plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Segmented ROI")
plt.axis('off')
plt.show()



# =========================
# PART 2: EDGE DETECTION
# =========================

image = cv2.imread('spider.png')

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5,5), 0)

edges = cv2.Canny(blur, 50, 150)


plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()



# Find contours

contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


result = image.copy()


for c in contours:

    if cv2.contourArea(c) > 50:

        x, y, w, h = cv2.boundingRect(c)

        cv2.rectangle(
            result,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )


plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Contour Detection")
plt.axis('off')
plt.show()



# =========================
# PART 3: OBJECT DETECTION
# =========================


config_file = 'deploy.prototxt'

weights_file = 'mobilenet_iter_73000.caffemodel'


if not os.path.exists(config_file) or not os.path.exists(weights_file):

    print("Model files not found → Skipping Object Detection")

else:

    net = cv2.dnn.readNetFromCaffe(
        config_file,
        weights_file
    )


    class_labels = {
        0:'background',
        1:'aeroplane',
        2:'bicycle',
        3:'bird',
        4:'boat',
        5:'bottle',
        6:'bus',
        7:'car',
        8:'cat',
        9:'chair',
        10:'cow',
        11:'diningtable',
        12:'dog',
        13:'horse',
        14:'motorbike',
        15:'person',
        16:'pottedplant',
        17:'sheep',
        18:'sofa',
        19:'train',
        20:'tvmonitor'
    }


    image = cv2.imread('spider.png')

    (h,w) = image.shape[:2]


    blob = cv2.dnn.blobFromImage(
        image,
        0.007843,
        (300,300),
        127.5
    )


    net.setInput(blob)

    detections = net.forward()


    for i in range(detections.shape[2]):

        confidence = detections[0,0,i,2]


        if confidence > 0.5:

            idx = int(detections[0,0,i,1])

            label = class_labels.get(idx,"Unknown")


            box = detections[0,0,i,3:7] * np.array([w,h,w,h])

            startX,startY,endX,endY = box.astype("int")


            cv2.rectangle(
                image,
                (startX,startY),
                (endX,endY),
                (0,255,0),
                2
            )


            cv2.putText(
                image,
                label,
                (startX,startY-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,0,0),
                2
            )


    plt.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))

    plt.title("Object Detection (MobileNet-SSD)")

    plt.axis('off')

    plt.show()
```

---

# **Output**

## **Original Image**

- The input image is displayed.

<img width="638" height="382" alt="641698159-dcbdb07d-6f35-4e94-85d7-d4867157beeb" src="https://github.com/user-attachments/assets/ebf5b773-f456-4482-b81e-b6a982fbc384" />


## **ROI Segmentation**

- The selected Region of Interest is extracted and displayed.

<img width="635" height="397" alt="641698266-763ede26-96fb-4b21-8955-aff183617939" src="https://github.com/user-attachments/assets/d1e82989-cc01-44d8-a94b-00632bb984fa" />


## **Canny Edge Detection**

- Edges of objects are detected using the Canny algorithm.

<img width="636" height="395" alt="641698381-46bf279d-f1bc-4ae6-ba18-ec0aae18af27" src="https://github.com/user-attachments/assets/709d354a-ff5e-4698-9cf1-9b97f150b9f4" />


## **Contour Detection**

- Object boundaries are identified using contours.

<img width="677" height="437" alt="641698523-cf7169c1-d2ff-44b7-887e-e0341e4dd59f" src="https://github.com/user-attachments/assets/796d1c6b-3d39-4a44-961c-1c0bc52c2214" />


## **Object Detection**

- Objects are detected using MobileNet-SSD.
- Bounding boxes and labels are displayed.

---

# **Result**

Thus, the Python program using OpenCV was successfully executed to perform image manipulation operations including **ROI extraction, edge detection, contour detection, and object detection**.
