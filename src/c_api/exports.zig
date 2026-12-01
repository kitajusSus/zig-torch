const std = @import("std");
const mm = @import("mm");
const add = @import("add");
const mul = @import("mul");
const relu = @import("relu");

pub export fn zigtorch_matrix_multiply(
    A_ptr: [*]const f32,
    B_ptr: [*]const f32,
    C_ptr: [*]f32,
    M: usize,
    N: usize,
    K: usize,
) callconv(.c) void {
    mm.zig_mm(A_ptr, B_ptr, C_ptr, M, N, K);
}

pub export fn zigtorch_tensor_add(
    a_ptr: [*]const f32,
    b_ptr: [*]const f32,
    result_ptr: [*]f32,
    size: usize,
) callconv(.c) void {
    add.addMatrices(a_ptr, b_ptr, result_ptr, size);
}

pub export fn zigtorch_tensor_mul(
    a_ptr: [*]const f32,
    b_ptr: [*]const f32,
    result_ptr: [*]f32,
    size: usize,
) callconv(.c) void {
    mul.multiplyMatrices(a_ptr, b_ptr, result_ptr, size);
}

pub export fn zigtorch_relu(
    input_ptr: [*]const f32,
    result_ptr: [*]f32,
    size: usize,
) callconv(.c) void {
    relu.relu(input_ptr, result_ptr, size);
}

pub export fn zigtorch_version() callconv(.c) [*:0]const u8 {
    return "ZigTorch 0.2.0-dev";
}

pub export fn zigtorch_tensor_add_strided(
    a_ptr: ?[*]const f32,
    b_ptr: ?[*]const f32,
    out_ptr: ?[*]f32,
    a_ndim: usize,
    a_shape: ?[*]const usize,
    a_strides: ?[*]const isize,
    b_ndim: usize,
    b_shape: ?[*]const usize,
    b_strides: ?[*]const isize,
    out_ndim: usize,
    out_shape: ?[*]const usize,
    out_strides: ?[*]const isize,
) callconv(.c) i32 {
    const ap = a_ptr orelse return -10;
    const bp = b_ptr orelse return -11;
    const outp = out_ptr orelse return -12;

    const as = a_shape orelse return -13;
    const astr = a_strides orelse return -14;
    const bs = b_shape orelse return -15;
    const bstr = b_strides orelse return -16;
    const os = out_shape orelse return -17;
    const ostr = out_strides orelse return -18;

    const tensor = @import("tensor");
    const a = tensor.TensorView.init(@constCast(ap), as[0..a_ndim], astr[0..a_ndim], 0) catch return -1;
    const b = tensor.TensorView.init(@constCast(bp), bs[0..b_ndim], bstr[0..b_ndim], 0) catch return -2;
    const out = tensor.TensorView.init(outp, os[0..out_ndim], ostr[0..out_ndim], 0) catch return -3;

    tensor.tensorAdd(a, b, out) catch return -4;
    return 0;
}

pub export fn zigtorch_tensor_matmul_strided(
    a_ptr: ?[*]const f32,
    b_ptr: ?[*]const f32,
    out_ptr: ?[*]f32,
    a_shape: ?[*]const usize,
    a_strides: ?[*]const isize,
    b_shape: ?[*]const usize,
    b_strides: ?[*]const isize,
    out_shape: ?[*]const usize,
    out_strides: ?[*]const isize,
) callconv(.c) i32 {
    const ap = a_ptr orelse return -10;
    const bp = b_ptr orelse return -11;
    const outp = out_ptr orelse return -12;

    const as = a_shape orelse return -13;
    const astr = a_strides orelse return -14;
    const bs = b_shape orelse return -15;
    const bstr = b_strides orelse return -16;
    const os = out_shape orelse return -17;
    const ostr = out_strides orelse return -18;

    const tensor = @import("tensor");
    const a = tensor.TensorView.init(@constCast(ap), as[0..2], astr[0..2], 0) catch return -1;
    const b = tensor.TensorView.init(@constCast(bp), bs[0..2], bstr[0..2], 0) catch return -2;
    const out = tensor.TensorView.init(outp, os[0..2], ostr[0..2], 0) catch return -3;

    tensor.tensorMatMul(a, b, out) catch return -4;
    return 0;
}


