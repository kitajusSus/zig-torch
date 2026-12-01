import os
import sys

import numpy as np

# Add local library path
sys.path.append("./python")
import zigtorch as zt

print(f"Loaded ZigTorch Version: {zt.version()}")

# 1. Test elementwise addition with automatic broadcasting
a = np.array([[1.0], [2.0]], dtype=np.float32)  # shape [2, 1]
b = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)  # shape [1, 3]

res_add = zt.tensor_add(a, b)
print("\nBroadcast Add:\n", res_add)

# 2. Test strided Matrix Multiplication (transpose view)
x = np.random.rand(2, 3).astype(np.float32)
y = np.random.rand(4, 3).astype(np.float32)  # y.T shape is [3, 4]

res_mm = zt.matrix_multiply(x, y.T)
print("\nMatMul Shape:", res_mm.shape)  # Expected shape: (2, 4)

# 3. Test elementwise multiplication and ReLU activation
m1 = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
m2 = np.array([2.0, 2.0, -1.0, 0.5], dtype=np.float32)

res_mul = zt.tensor_mul(m1, m2)
res_relu = zt.relu(res_mul)

print("\nElementwise Multiply:", res_mul)
print("ReLU Activation:", res_relu)
