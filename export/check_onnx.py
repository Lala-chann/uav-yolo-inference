import onnxruntime as ort
import numpy as np
import cv2

# 1. Load the ONNX model
session = ort.InferenceSession("models/best.onnx")
input_name = session.get_inputs()[0].name


# 2.Prepare the input data
img = cv2.imread("data/bus.jpg")
assert img is not None, "Image not found or unable to load."


# Preprocessing: resize 640 x640, BGR to RGB, /255, float 32
img = cv2.resize(img, (640,640))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32)
img = img / 255.0



# 4. Format: (H, W, 3) -> (1, 3, H, W)
img = np.transpose(img, (2, 0, 1))
img = np.expand_dims(img, axis=0)



# 5. Run inference
outputs = session.run(None, {input_name: img})
print(outputs[0].shape)