import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("model.onnx")
sample_input = np.random.randn(4, 10).astype(np.float32)  # Batch of 4
logits = session.run(["logits"], {"input": sample_input})[0]
