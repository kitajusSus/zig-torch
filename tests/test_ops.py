import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "python"))
import zigtorch as zt

def test_mul_basic():
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    out_zig = zt.tensor_mul(a, b)
    out_np = a * b
    assert np.allclose(out_zig, out_np)

def test_relu_basic():
    x = np.array([-2.0, 0.0, 3.5, -0.5, 10.0], dtype=np.float32)
    out_zig = zt.relu(x)
    out_np = np.maximum(0, x)
    assert np.allclose(out_zig, out_np)

if __name__ == "__main__":
    test_mul_basic()
    test_relu_basic()
    print("✓ All python op tests passed successfully!")
