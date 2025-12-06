
import onnxruntime as ort
import numpy as np
import cv2

session = ort.InferenceSession("models/best.onnx", providers=["CPUExecutionProvider"])

input_name = session.get_inputs()[0].name
print("Input name:", input_name)

# Dummy image (640x640)
img = np.random.rand(1, 3, 640, 640).astype(np.float32)

out = session.run(None, {input_name: img})

print("\nNumber of outputs:", len(out))
for i, o in enumerate(out):
    print(f"Output {i} shape:", np.array(o).shape)
