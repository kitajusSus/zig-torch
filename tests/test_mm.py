import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "python"))
from zigtorch import matrix_multiply

try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:
    def parametrize(*args, **kwargs):
        return lambda f: f

@parametrize(
    "shape_a, shape_b",
    [
        ((2, 3), (3, 2)),
        ((4, 4), (4, 4)),
        ((16, 16), (16, 16)),
    ],
)
def test_zig_mm_matches_numpy(shape_a, shape_b):
    A = np.random.rand(*shape_a).astype(np.float32)
    B = np.random.rand(*shape_b).astype(np.float32)

    zig_out = matrix_multiply(A, B)
    np_out = A @ B

    assert np.allclose(zig_out, np_out, rtol=1e-5, atol=1e-5)

def test_dimension_mismatch_raises():
    A = np.random.rand(2, 3).astype(np.float32)
    B = np.random.rand(4, 2).astype(np.float32)

    try:
        matrix_multiply(A, B)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

if __name__ == "__main__":
    for sa, sb in [((2, 3), (3, 2)), ((4, 4), (4, 4)), ((16, 16), (16, 16))]:
        test_zig_mm_matches_numpy(sa, sb)
    test_dimension_mismatch_raises()
    print("✓ All test_mm tests passed!")

