const std = @import("std");
const builtin = @import("builtin");

pub const MAX_DIMS = 8;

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

pub const OPTIMAL_ALIGNMENT = VEC_SIZE * @sizeOf(f32);

pub fn isAligned(ptr: [*]const f32, alignment: usize) bool {
    return (@intFromPtr(ptr) % alignment) == 0;
}

pub const TensorError = error{
    DimensionMismatch,
    IncompatibleShapes,
    IndexOutOfBounds,
};

pub const TensorView = struct {
    data: [*]f32,
    ndim: usize,
    shape: [MAX_DIMS]usize,
    strides: [MAX_DIMS]isize, // strides in elements
    offset: usize, // offset in elements from the start of data

    pub fn init(data: [*]f32, shape: []const usize, strides: []const isize, offset: usize) TensorError!TensorView {
        if (shape.len > MAX_DIMS) return TensorError.DimensionMismatch;
        if (strides.len > MAX_DIMS) return TensorError.DimensionMismatch;
        if (shape.len != strides.len) return TensorError.DimensionMismatch;

        var self = TensorView{
            .data = data,
            .ndim = shape.len,
            .shape = @splat(0),
            .strides = @splat(0),
            .offset = offset,
        };

        for (0..shape.len) |i| {
            self.shape[i] = shape[i];
            self.strides[i] = strides[i];
        }

        return self;
    }

    pub fn size(self: TensorView) usize {
        if (self.ndim == 0) return 0;
        var total: usize = 1;
        for (0..self.ndim) |i| {
            total *= self.shape[i];
        }
        return total;
    }

    pub fn isContiguous(self: TensorView) bool {
        if (self.ndim == 0) return true;
        var expected_stride: isize = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            if (self.shape[i] > 1) {
                if (self.strides[i] != expected_stride) return false;
                expected_stride *= @intCast(self.shape[i]);
            }
        }
        return true;
    }

    pub fn broadcastTo(self: TensorView, target_shape: []const usize) TensorError!TensorView {
        if (target_shape.len > MAX_DIMS) return TensorError.DimensionMismatch;

        var new_shape: [MAX_DIMS]usize = @splat(1);
        var new_strides: [MAX_DIMS]isize = @splat(0);

        const self_ndim = self.ndim;
        const target_ndim = target_shape.len;

        if (self_ndim > target_ndim) return TensorError.IncompatibleShapes;

        var i: usize = 0;
        while (i < target_ndim) : (i += 1) {
            const target_dim = target_shape[target_ndim - 1 - i];

            if (i < self_ndim) {
                const self_dim = self.shape[self_ndim - 1 - i];
                const self_stride = self.strides[self_ndim - 1 - i];

                if (self_dim == target_dim) {
                    new_shape[target_ndim - 1 - i] = target_dim;
                    new_strides[target_ndim - 1 - i] = self_stride;
                } else if (self_dim == 1) {
                    new_shape[target_ndim - 1 - i] = target_dim;
                    new_strides[target_ndim - 1 - i] = 0; // 0 stride broadcasts the value
                } else {
                    return TensorError.IncompatibleShapes;
                }
            } else {
                new_shape[target_ndim - 1 - i] = target_dim;
                new_strides[target_ndim - 1 - i] = 0;
            }
        }

        return TensorView{
            .data = self.data,
            .ndim = target_ndim,
            .shape = new_shape,
            .strides = new_strides,
            .offset = self.offset,
        };
    }
};

/// Perform element-wise addition of two TensorViews into a result TensorView.
/// Supports arbitrary strides and broadcasting!
pub fn tensorAdd(a: TensorView, b: TensorView, out: TensorView) TensorError!void {
    const out_shape = out.shape[0..out.ndim];

    // Broadcast inputs to match output shape
    const a_bc = try a.broadcastTo(out_shape);
    const b_bc = try b.broadcastTo(out_shape);

    const total_elements = out.size();
    if (total_elements == 0) return;

    // Fast path: if all are contiguous, do flat 1D addition
    if (a_bc.isContiguous() and b_bc.isContiguous() and out.isContiguous()) {
        const a_ptr = a_bc.data + a_bc.offset;
        const b_ptr = b_bc.data + b_bc.offset;
        const out_ptr = out.data + out.offset;

        var i: usize = 0;
        if (isAligned(a_ptr, OPTIMAL_ALIGNMENT) and isAligned(b_ptr, OPTIMAL_ALIGNMENT) and isAligned(out_ptr, OPTIMAL_ALIGNMENT)) {
            // Aligned SIMD path
            while (i + VEC_SIZE <= total_elements) : (i += VEC_SIZE) {
                const va: *const align(OPTIMAL_ALIGNMENT) @Vector(VEC_SIZE, f32) = @alignCast(@ptrCast(a_ptr + i));
                const vb: *const align(OPTIMAL_ALIGNMENT) @Vector(VEC_SIZE, f32) = @alignCast(@ptrCast(b_ptr + i));
                const vout: *align(OPTIMAL_ALIGNMENT) @Vector(VEC_SIZE, f32) = @alignCast(@ptrCast(out_ptr + i));
                vout.* = va.* + vb.*;
            }
        } else {
            // Unaligned SIMD path
            while (i + VEC_SIZE <= total_elements) : (i += VEC_SIZE) {
                const va: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(a_ptr + i);
                const vb: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(b_ptr + i);
                const vout: *align(4) @Vector(VEC_SIZE, f32) = @ptrCast(out_ptr + i);
                vout.* = va.* + vb.*;
            }
        }

        // Remainder loop
        while (i < total_elements) : (i += 1) {
            out_ptr[i] = a_ptr[i] + b_ptr[i];
        }
        return;
    }

    // Slow path: N-dimensional strided iterator
    var coord: [MAX_DIMS]usize = @splat(0);
    var index_a: isize = @intCast(a_bc.offset);
    var index_b: isize = @intCast(b_bc.offset);
    var index_out: isize = @intCast(out.offset);

    const ndim = out.ndim;
    const shape = out.shape;
    const strides_a = a_bc.strides;
    const strides_b = b_bc.strides;
    const strides_out = out.strides;

    var i: usize = 0;
    while (i < total_elements) : (i += 1) {
        out.data[@intCast(index_out)] = a_bc.data[@intCast(index_a)] + b_bc.data[@intCast(index_b)];

        if (ndim == 0) break;

        // Advance coordinates
        var d = ndim - 1;
        while (true) {
            coord[d] += 1;
            index_a += strides_a[d];
            index_b += strides_b[d];
            index_out += strides_out[d];

            if (coord[d] < shape[d]) {
                break;
            } else {
                // Reset this dimension
                coord[d] = 0;
                // Roll back the index for this dimension
                index_a -= strides_a[d] * @as(isize, @intCast(shape[d]));
                index_b -= strides_b[d] * @as(isize, @intCast(shape[d]));
                index_out -= strides_out[d] * @as(isize, @intCast(shape[d]));

                if (d == 0) break;
                d -= 1;
            }
        }
    }
}

/// Perform matrix multiplication of two 2D TensorViews.
/// A is M x K, B is K x N, out is M x N.
/// Supports arbitrary strides!
pub fn tensorMatMul(a: TensorView, b: TensorView, out: TensorView) TensorError!void {
    if (a.ndim != 2 or b.ndim != 2 or out.ndim != 2) return TensorError.DimensionMismatch;

    const M = a.shape[0];
    const K = a.shape[1];
    const N = b.shape[1];

    if (b.shape[0] != K) return TensorError.IncompatibleShapes;
    if (out.shape[0] != M or out.shape[1] != N) return TensorError.IncompatibleShapes;

    // Strides
    const sa_r = a.strides[0];
    const sa_c = a.strides[1];
    const sb_r = b.strides[0];
    const sb_c = b.strides[1];
    const sout_r = out.strides[0];
    const sout_c = out.strides[1];

    const a_offset: isize = @intCast(a.offset);
    const b_offset: isize = @intCast(b.offset);
    const out_offset: isize = @intCast(out.offset);

    // Fast path: if row-major and contiguous, use optimized block GEMM helper
    // Row-major contiguous strides: row stride = num cols, col stride = 1
    if (sa_r == @as(isize, @intCast(K)) and sa_c == 1 and
        sb_r == @as(isize, @intCast(N)) and sb_c == 1 and
        sout_r == @as(isize, @intCast(N)) and sout_c == 1)
    {
        const A_ptr = a.data + a.offset;
        const B_ptr = b.data + b.offset;
        const Out_ptr = out.data + out.offset;

        // Call the mm implementation
        @import("mm").zig_mm(A_ptr, B_ptr, Out_ptr, M, N, K);
        return;
    }

    // Fallback: General strided matrix multiplication
    for (0..M) |i| {
        for (0..N) |j| {
            var sum: f32 = 0.0;
            for (0..K) |k| {
                const idx_a = a_offset + @as(isize, @intCast(i)) * sa_r + @as(isize, @intCast(k)) * sa_c;
                const idx_b = b_offset + @as(isize, @intCast(k)) * sb_r + @as(isize, @intCast(j)) * sb_c;
                sum += a.data[@intCast(idx_a)] * b.data[@intCast(idx_b)];
            }
            const idx_out = out_offset + @as(isize, @intCast(i)) * sout_r + @as(isize, @intCast(j)) * sout_c;
            out.data[@intCast(idx_out)] = sum;
        }
    }
}

test "tensor add contiguous" {
    var a_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b_data = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var out_data = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    const shape = [_]usize{ 2, 2 };
    const strides = [_]isize{ 2, 1 };

    const a = try TensorView.init(&a_data, &shape, &strides, 0);
    const b = try TensorView.init(&b_data, &shape, &strides, 0);
    const out = try TensorView.init(&out_data, &shape, &strides, 0);

    try tensorAdd(a, b, out);

    try std.testing.expectEqual(@as(f32, 6.0), out_data[0]);
    try std.testing.expectEqual(@as(f32, 8.0), out_data[1]);
    try std.testing.expectEqual(@as(f32, 10.0), out_data[2]);
    try std.testing.expectEqual(@as(f32, 12.0), out_data[3]);
}

test "tensor add broadcast" {
    var a_data = [_]f32{ 1.0, 2.0 }; // shape [2, 1]
    var b_data = [_]f32{ 10.0, 20.0, 30.0 }; // shape [1, 3]
    var out_data: [6]f32 = @splat(0); // shape [2, 3]

    const a = try TensorView.init(&a_data, &[_]usize{ 2, 1 }, &[_]isize{ 1, 1 }, 0);
    const b = try TensorView.init(&b_data, &[_]usize{ 1, 3 }, &[_]isize{ 3, 1 }, 0);
    const out = try TensorView.init(&out_data, &[_]usize{ 2, 3 }, &[_]isize{ 3, 1 }, 0);

    try tensorAdd(a, b, out);

    // Row 0: 1.0 + 10.0, 1.0 + 20.0, 1.0 + 30.0
    try std.testing.expectEqual(@as(f32, 11.0), out_data[0]);
    try std.testing.expectEqual(@as(f32, 21.0), out_data[1]);
    try std.testing.expectEqual(@as(f32, 31.0), out_data[2]);

    // Row 1: 2.0 + 10.0, 2.0 + 20.0, 2.0 + 30.0
    try std.testing.expectEqual(@as(f32, 12.0), out_data[3]);
    try std.testing.expectEqual(@as(f32, 22.0), out_data[4]);
    try std.testing.expectEqual(@as(f32, 32.0), out_data[5]);
}

test "tensor matmul transposed" {
    // A: 2x3
    var a_data = [_]f32{
        1, 2, 3,
        4, 5, 6,
    };
    // B: 3x2, transposed from:
    // [ 7, 8 ]
    // [ 9, 10 ]
    // [ 11, 12 ]
    // B_transposed stored row-major is:
    // [ 7, 9, 11 ]
    // [ 8, 10, 12 ]
    // If we view it as 3x2 with column-major strides (which is equivalent to transpose):
    var b_data = [_]f32{
        7, 8,
        9, 10,
        11, 12,
    };
    var out_data: [4]f32 = @splat(0);

    const a = try TensorView.init(&a_data, &[_]usize{ 2, 3 }, &[_]isize{ 3, 1 }, 0);
    // B is viewed as 3x2 with strides [1, 3] (column-major) instead of [2, 1]
    const b = try TensorView.init(&b_data, &[_]usize{ 3, 2 }, &[_]isize{ 2, 1 }, 0);
    const out = try TensorView.init(&out_data, &[_]usize{ 2, 2 }, &[_]isize{ 2, 1 }, 0);

    try tensorMatMul(a, b, out);

    try std.testing.expectApproxEqAbs(58.0, out_data[0], 1e-4);
    try std.testing.expectApproxEqAbs(64.0, out_data[1], 1e-4);
    try std.testing.expectApproxEqAbs(139.0, out_data[2], 1e-4);
    try std.testing.expectApproxEqAbs(154.0, out_data[3], 1e-4);
}

// -----------------------------------------------------------------------------
// DATA-ORIENTED DESIGN (DOD): AUTOGRAD & TENSOR GRAPH COMPUTATION TAPE
// -----------------------------------------------------------------------------

pub const OpType = enum {
    Leaf,
    Add,
    MatMul,
    Mul,
    ReLU,
};

/// Structure-of-Arrays (SoA) dense tape layout for graph nodes.
/// Avoids pointer-chasing and allocation overhead during backpropagation.
pub const GraphStorage = struct {
    ops: std.ArrayListUnmanaged(OpType) = .{},
    left_input: std.ArrayListUnmanaged(u32) = .{},
    right_input: std.ArrayListUnmanaged(u32) = .{},
    requires_grad: std.ArrayListUnmanaged(bool) = .{},

    pub fn deinit(self: *GraphStorage, allocator: std.mem.Allocator) void {
        self.ops.deinit(allocator);
        self.left_input.deinit(allocator);
        self.right_input.deinit(allocator);
        self.requires_grad.deinit(allocator);
    }

    pub fn addLeafNode(self: *GraphStorage, allocator: std.mem.Allocator, req_grad: bool) !u32 {
        const id: u32 = @intCast(self.ops.items.len);
        try self.ops.append(allocator, .Leaf);
        try self.left_input.append(allocator, id);
        try self.right_input.append(allocator, id);
        try self.requires_grad.append(allocator, req_grad);
        return id;
    }

    pub fn addOpNode(self: *GraphStorage, allocator: std.mem.Allocator, op: OpType, in1: u32, in2: u32) !u32 {
        const id: u32 = @intCast(self.ops.items.len);
        const req_grad = self.requires_grad.items[in1] or self.requires_grad.items[in2];
        try self.ops.append(allocator, op);
        try self.left_input.append(allocator, in1);
        try self.right_input.append(allocator, in2);
        try self.requires_grad.append(allocator, req_grad);
        return id;
    }

    pub fn len(self: GraphStorage) usize {
        return self.ops.items.len;
    }
};

/// 64-byte aligned Bump Allocator for fast intermediate tensor allocations
pub const TensorArena = struct {
    arena: std.heap.ArenaAllocator,

    pub fn init(child_allocator: std.mem.Allocator) TensorArena {
        return .{
            .arena = std.heap.ArenaAllocator.init(child_allocator),
        };
    }

    pub fn allocTensorData(self: *TensorArena, count: usize) ![]align(64) f32 {
        return self.arena.allocator().alignedAlloc(f32, 64, count);
    }

    pub fn reset(self: *TensorArena) void {
        _ = self.arena.reset(.retain_capacity);
    }

    pub fn deinit(self: *TensorArena) void {
        self.arena.deinit();
    }
};

test "DOD graph tape recording" {
    var graph = GraphStorage{};
    defer graph.deinit(std.testing.allocator);

    const x = try graph.addLeafNode(std.testing.allocator, true);
    const w = try graph.addLeafNode(std.testing.allocator, true);
    const b = try graph.addLeafNode(std.testing.allocator, false);

    const xw = try graph.addOpNode(std.testing.allocator, .MatMul, x, w);
    const out = try graph.addOpNode(std.testing.allocator, .Add, xw, b);

    try std.testing.expectEqual(@as(usize, 5), graph.len());
    try std.testing.expectEqual(OpType.Add, graph.ops.items[out]);
    try std.testing.expectEqual(true, graph.requires_grad.items[out]);
}

test "TensorArena aligned allocation" {
    var tensor_arena = TensorArena.init(std.testing.allocator);
    defer tensor_arena.deinit();

    const data = try tensor_arena.allocTensorData(1024);
    try std.testing.expectEqual(@as(usize, 1024), data.len);
    try std.testing.expect((@intFromPtr(data.ptr) % 64) == 0);
}



