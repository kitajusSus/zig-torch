const std = @import("std");
const builtin = @import("builtin");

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

const BLOCK_SIZE = 128;
fn zig_mm_worker(
    A: [*]const f32,
    B: [*]const f32,
    C: [*]f32,
    M: usize,
    N: usize,
    K: usize,
    i_start: usize,
    i_end: usize,
) void {
    _ = M;
    var i_0 = i_start;
    while (i_0 < i_end) : (i_0 += BLOCK_SIZE) {
        const i_block_end = @min(i_0 + BLOCK_SIZE, i_end);

        var k0: usize = 0;
        while (k0 < K) : (k0 += BLOCK_SIZE) {
            const k_end = @min(k0 + BLOCK_SIZE, K);

            var j0: usize = 0;
            while (j0 < N) : (j0 += BLOCK_SIZE) {
                const j_end = @min(j0 + BLOCK_SIZE, N);
                multiplyBlock(A, B, C, i_0, i_block_end, j0, j_end, k0, k_end, K, N);
            }
        }
    }
}

pub const Worker = struct {
    thread: std.Thread = undefined,
    work_ready: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    work_done: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),
    A: [*]const f32 = undefined,
    B: [*]const f32 = undefined,
    C: [*]f32 = undefined,
    M: usize = 0,
    N: usize = 0,
    K: usize = 0,
    start: usize = 0,
    end: usize = 0,
};

pub const ThreadPool = struct {
    workers: []Worker,
    shutdown: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(allocator: std.mem.Allocator, count: usize) !*ThreadPool {
        const pool = try allocator.create(ThreadPool);
        pool.workers = try allocator.alloc(Worker, count);
        pool.shutdown.store(false, .monotonic);

        for (0..count) |i| {
            pool.workers[i] = .{};
            pool.workers[i].thread = try std.Thread.spawn(.{}, workerLoop, .{ &pool.workers[i], &pool.shutdown });
        }
        return pool;
    }

    fn workerLoop(w: *Worker, shutdown: *std.atomic.Value(bool)) void {
        while (!shutdown.load(.monotonic)) {
            if (w.work_ready.load(.acquire)) {
                zig_mm_worker(w.A, w.B, w.C, w.M, w.N, w.K, w.start, w.end);
                w.work_ready.store(false, .release);
                w.work_done.store(true, .release);
            } else {
                std.Thread.yield() catch {};
            }
        }
    }

    pub fn run(pool: *ThreadPool, A: [*]const f32, B: [*]const f32, C: [*]f32, M: usize, N: usize, K: usize, num_threads: usize) void {
        const rows_per_thread = M / num_threads;
        const active = @min(num_threads, pool.workers.len);

        for (0..active) |t| {
            const start = t * rows_per_thread;
            const end = if (t == active - 1) M else (t + 1) * rows_per_thread;

            if (start < end) {
                const w = &pool.workers[t];
                w.work_done.store(false, .monotonic);
                w.A = A;
                w.B = B;
                w.C = C;
                w.M = M;
                w.N = N;
                w.K = K;
                w.start = start;
                w.end = end;
                w.work_ready.store(true, .release);
            }
        }

        for (0..active) |t| {
            const w = &pool.workers[t];
            while (!w.work_done.load(.acquire)) {
                std.Thread.yield() catch {};
            }
        }
    }
};

pub const SpinMutex = struct {
    flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn lock(self: *SpinMutex) void {
        while (self.flag.swap(true, .acquire)) {
            std.Thread.yield() catch {};
        }
    }

    pub fn unlock(self: *SpinMutex) void {
        self.flag.store(false, .release);
    }
};

var global_thread_pool: ?*ThreadPool = null;
var pool_spin_mutex: SpinMutex = .{};

fn getOrInitPool() ?*ThreadPool {
    if (global_thread_pool) |p| return p;
    pool_spin_mutex.lock();
    defer pool_spin_mutex.unlock();
    if (global_thread_pool) |p| return p;

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const num_threads = @min(cpu_count, 16);
    if (ThreadPool.init(std.heap.page_allocator, num_threads)) |p| {
        global_thread_pool = p;
        return p;
    } else |_| return null;
}

pub export fn zig_mm(
    A: [*]const f32,
    B: [*]const f32,
    C: [*]f32,
    M: usize,
    N: usize,
    K: usize,
) callconv(.c) void {
    @memset(C[0 .. M * N], 0.0);

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const work_size = M * N * K;

    if (work_size < 128 * 128 * 128 or cpu_count <= 1) {
        zig_mm_worker(A, B, C, M, N, K, 0, M);
        return;
    }

    if (getOrInitPool()) |pool| {
        const num_threads = @min(cpu_count, 16);
        pool.run(A, B, C, M, N, K, num_threads);
    } else {
        zig_mm_worker(A, B, C, M, N, K, 0, M);
    }
}


inline fn multiplyBlock(
    A: [*]const f32,
    B: [*]const f32,
    C: [*]f32,
    i_start: usize,
    i_end: usize,
    j_start: usize,
    j_end: usize,
    k_start: usize,
    k_end: usize,
    K: usize,
    N: usize,
) void {
    for (i_start..i_end) |i| {
        for (k_start..k_end) |k| {
            const a_val = A[i * K + k];
            const a_vec: @Vector(VEC_SIZE, f32) = @splat(a_val);

            var j = j_start;
            while (j + VEC_SIZE <= j_end) : (j += VEC_SIZE) {
                const b_ptr = B + k * N + j;
                const c_ptr = C + i * N + j;

                if (isAligned(b_ptr, OPTIMAL_ALIGNMENT) and isAligned(c_ptr, OPTIMAL_ALIGNMENT)) {
                    const vb: *const align(OPTIMAL_ALIGNMENT) @Vector(VEC_SIZE, f32) = @alignCast(@ptrCast(b_ptr));
                    const vc: *align(OPTIMAL_ALIGNMENT) @Vector(VEC_SIZE, f32) = @alignCast(@ptrCast(c_ptr));
                    vc.* += a_vec * vb.*;
                } else {
                    const vb: *const align(4) @Vector(VEC_SIZE, f32) = @ptrCast(b_ptr);
                    const vc: *align(4) @Vector(VEC_SIZE, f32) = @ptrCast(c_ptr);
                    vc.* += a_vec * vb.*;
                }
            }
            while (j < j_end) : (j += 1) {
                C[i * N + j] += a_val * B[k * N + j];
            }
        }
    }
}

test "zig_mm small correctness 2x3 * 3x2" {
    var A = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var B = [_]f32{ 7, 8, 9, 10, 11, 12 };
    var C: [4]f32 = @splat(0);

    zig_mm(&A, &B, &C, 2, 2, 3);

    try std.testing.expectApproxEqAbs(58, C[0], 1e-4);
    try std.testing.expectApproxEqAbs(64, C[1], 1e-4);
    try std.testing.expectApproxEqAbs(139, C[2], 1e-4);
    try std.testing.expectApproxEqAbs(154, C[3], 1e-4);
}

test "zig_mm identity 4x4" {
    var A = [_]f32{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    var B = [_]f32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 16,
    };
    var C: [16]f32 = @splat(0);

    zig_mm(&A, &B, &C, 4, 4, 4);

    try std.testing.expectApproxEqAbs(1, C[0], 1e-4);
    try std.testing.expectApproxEqAbs(6, C[5], 1e-4);
    try std.testing.expectApproxEqAbs(11, C[10], 1e-4);
    try std.testing.expectApproxEqAbs(16, C[15], 1e-4);
}

test "zig_mm 2x2 correctness" {
    const a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var c = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    zig_mm(&a, &b, &c, 2, 2, 2);

    try std.testing.expectEqual(@as(f32, 19.0), c[0]);
    try std.testing.expectEqual(@as(f32, 22.0), c[1]);
    try std.testing.expectEqual(@as(f32, 43.0), c[2]);
    try std.testing.expectEqual(@as(f32, 50.0), c[3]);
}

// -----------------------------------------------------------------------------
// EXPERIMENTAL DRAFT / SCRATCHPAD PROPOSALS FOR FUTURE HIGH-PERF ENGINE
// -----------------------------------------------------------------------------

// Proposal 1: Packed B panel buffer GEMM for L2 Cache Locality
// Option to pre-pack B memory layout to avoid stride misses during inner kernel loop:
// pub fn zig_mm_packed(
//     A: [*]const f32,
//     B: [*]const f32,
//     C: [*]f32,
//     M: usize,
//     N: usize,
//     K: usize,
//     allocator: std.mem.Allocator,
// ) !void {
//     // 1. Allocate packed buffer for B blocks (K x N)
//     const packed_B = try allocator.alloc(f32, K * N);
//     defer allocator.free(packed_B);
//
//     // Pack B into panel order (e.g. 8x8 or 16x16 tiles)
//     // TODO: Benchmark tile packing overhead vs cache speed gain on large matrices (N > 1024)
//     // var p: usize = 0;
//     // for (0..K / 8) |bk| {
//     //     for (0..N / 8) |bn| {
//     //         for (0..8) |r| {
//     //             for (0..8) |c| {
//     //                 packed_B[p] = B[(bk * 8 + r) * N + (bn * 8 + c)];
//     //                 p += 1;
//     //             }
//     //         }
//     //     }
//     // }
// }

// Proposal 2: Fused GEMM + Bias + ReLU Kernel
// Reduces memory bandwidth by applying activation functions directly in L1 registers
// pub fn zig_fused_mm_bias_relu(
//     A: [*]const f32,
//     B: [*]const f32,
//     bias: ?[*]const f32,
//     C: [*]f32,
//     M: usize,
//     N: usize,
//     K: usize,
// ) void {
//     // Standard GEMM first
//     zig_mm(A, B, C, M, N, K);
//
//     // Fused elementwise post-processing
//     for (0..M) |i| {
//         for (0..N) |j| {
//             var val = C[i * N + j];
//             if (bias) |b| {
//                 val += b[j];
//             }
// Proposal 3: Zero-Padding GEMM for Odd Matrix Dimensions
// Pads M, N, K to multiples of VEC_SIZE (4, 8, or 16) to eliminate scalar remainder loops
// pub fn padToMultiple(val: usize, multiple: usize) usize {
//     return ((val + multiple - 1) / multiple) * multiple;
// }
//
// pub fn zig_mm_padded(
//     A: [*]const f32,
//     B: [*]const f32,
//     C: [*]f32,
//     M: usize,
//     N: usize,
//     K: usize,
//     allocator: std.mem.Allocator,
// ) !void {
//     const M_padded = padToMultiple(M, VEC_SIZE);
//     const N_padded = padToMultiple(N, VEC_SIZE);
//     const K_padded = padToMultiple(K, VEC_SIZE);
//
//     // If already aligned, bypass allocation
//     if (M == M_padded and N == N_padded and K == K_padded) {
//         zig_mm(A, B, C, M, N, K);
//         return;
//     }
//
//     // 1. Allocate zero-filled padded temporary matrices
//     const A_pad = try allocator.alloc(f32, M_padded * K_padded);
//     defer allocator.free(A_pad);
//     @memset(A_pad, 0);
//
//     const B_pad = try allocator.alloc(f32, K_padded * N_padded);
//     defer allocator.free(B_pad);
//     @memset(B_pad, 0);
//
//     const C_pad = try allocator.alloc(f32, M_padded * N_padded);
//     defer allocator.free(C_pad);
//     @memset(C_pad, 0);
//
//     // 2. Copy original elements into padded buffers
//     for (0..M) |i| {
//         @memcpy(A_pad[i * K_padded .. i * K_padded + K], A[i * K .. i * K + K]);
//     }
//     for (0..K) |k| {
//         @memcpy(B_pad[k * N_padded .. k * N_padded + N], B[k * N .. k * N + N]);
//     }
//
//     // 3. Fast pure-SIMD Matrix Multiply
//     zig_mm(A_pad.ptr, B_pad.ptr, C_pad.ptr, M_padded, N_padded, K_padded);
//
//     // 4. Extract result submatrix back into C
//     for (0..M) |i| {
//         @memcpy(C[i * N .. i * N + N], C_pad[i * N_padded .. i * N_padded + N]);
//     }
// }



