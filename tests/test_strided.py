import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "python"))
import zigtorch as zt

def test_matmul_transposed():
    A = np.random.rand(4, 5).astype(np.float32)
    B = np.random.rand(6, 5).astype(np.float32)  # B is 6x5, so B.T is 5x6

    # B.T is non-contiguous, strides will be changed!
    out_zig = zt.matrix_multiply(A, B.T)
    out_np = A @ B.T

    assert np.allclose(out_zig, out_np, rtol=1e-5, atol=1e-5)

def test_matmul_sliced():
    A = np.random.rand(10, 10).astype(np.float32)
    B = np.random.rand(10, 10).astype(np.float32)

    # Sliced views
    A_slice = A[::2, :5]
    B_slice = B[:5, ::2]

    out_zig = zt.matrix_multiply(A_slice, B_slice)
    out_np = A_slice @ B_slice

    assert np.allclose(out_zig, out_np, rtol=1e-5, atol=1e-5)

def test_add_broadcasting():
    A = np.random.rand(1, 4).astype(np.float32)
    B = np.random.rand(3, 1).astype(np.float32)

    out_zig = zt.tensor_add(A, B)
    out_np = A + B

    assert out_zig.shape == (3, 4)
    assert np.allclose(out_zig, out_np, rtol=1e-5, atol=1e-5)

def test_add_sliced():
    A = np.random.rand(10, 10).astype(np.float32)
    B = np.random.rand(10, 10).astype(np.float32)

    A_slice = A[::2, ::2]
    B_slice = B[::2, ::2]

    out_zig = zt.tensor_add(A_slice, B_slice)
    out_np = A_slice + B_slice

    assert np.allclose(out_zig, out_np, rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_matmul_transposed()
    test_matmul_sliced()
    test_add_broadcasting()
    test_add_sliced()
    print("✓ All test_strided tests passed!")

