const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

pub const VEC_SIZE: usize = switch (builtin.cpu.arch) {
    .x86, .x86_64 => if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f))
        @as(usize, 16)
    else if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx))
        @as(usize, 8)
    else
        @as(usize, 4),
    .aarch64, .arm => 4,
    else => 4,
};

/// Add two matrices element-wise using SIMD vectorization
pub fn addMatrices(a_ptr: [*]const f32, b_ptr: [*]const f32, result_ptr: [*]f32, len: usize) void {
    var i: usize = 0;
    while (i + VEC_SIZE <= len) : (i += VEC_SIZE) {
        const va: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(a_ptr + i);
        const vb: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(b_ptr + i);
        const vout: *align(4) @Vector(VEC_SIZE, f32) = @ptrCast(result_ptr + i);
        vout.* = va.* + vb.*;
    }
    while (i < len) : (i += 1) {
        result_ptr[i] = a_ptr[i] + b_ptr[i];
    }
}

test "matrix addition" {
    const a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var result = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    addMatrices(&a, &b, &result, 4);

    try testing.expectEqual(@as(f32, 6.0), result[0]);
    try testing.expectEqual(@as(f32, 8.0), result[1]);
    try testing.expectEqual(@as(f32, 10.0), result[2]);
    try testing.expectEqual(@as(f32, 12.0), result[3]);
}

