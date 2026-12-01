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

/// Apply Rectified Linear Unit (ReLU) activation using SIMD max vectorization: max(0, x)
pub fn relu(input_ptr: [*]const f32, result_ptr: [*]f32, len: usize) void {
    const zero_vec: @Vector(VEC_SIZE, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + VEC_SIZE <= len) : (i += VEC_SIZE) {
        const vin: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(input_ptr + i);
        const vout: *align(4) @Vector(VEC_SIZE, f32) = @ptrCast(result_ptr + i);
        vout.* = @max(zero_vec, vin.*);
    }
    while (i < len) : (i += 1) {
        result_ptr[i] = @max(0.0, input_ptr[i]);
    }
}

test "relu activation correctness" {
    const input = [_]f32{ -2.5, 0.0, 1.5, -0.1, 4.0 };
    var result = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0 };

    relu(&input, &result, 5);

    try testing.expectEqual(@as(f32, 0.0), result[0]);
    try testing.expectEqual(@as(f32, 0.0), result[1]);
    try testing.expectEqual(@as(f32, 1.5), result[2]);
    try testing.expectEqual(@as(f32, 0.0), result[3]);
    try testing.expectEqual(@as(f32, 4.0), result[4]);
}

