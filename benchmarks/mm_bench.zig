const std = @import("std");
const mm = @import("mm");
const Io = std.Io; // Threaded IO interface for high-precision time measurement

pub fn main() !void {
    var debug_alloc = std.heap.DebugAllocator(.{}){};
    defer _ = debug_alloc.deinit();
    const allocator = debug_alloc.allocator();

    var threaded = Io.Threaded.init(allocator, .{
        .environ = .empty,
    });
    defer threaded.deinit();
    const io = threaded.io();

    std.debug.print("Matrix Multiplication Benchmark\n\n", .{});

    benchmark(io, 64, 64, 64, 100);
    benchmark(io, 128, 128, 128, 50);
    benchmark(io, 256, 256, 256, 20);
    benchmark(io, 512, 512, 512, 10);
    benchmark(io, 1024, 1024, 1024, 5);
}

fn benchmark(io: Io, m: usize, n: usize, k: usize, iterations: usize) void {
    const allocator = std.heap.page_allocator;

    const a = allocator.alloc(f32, m * k) catch return;
    defer allocator.free(a);
    const b = allocator.alloc(f32, k * n) catch return;
    defer allocator.free(b);
    const c = allocator.alloc(f32, m * n) catch return;
    defer allocator.free(c);

    var prng = std.Random.DefaultPrng.init(0);
    const rand = prng.random();

    for (a) |*v| v.* = rand.float(f32);
    for (b) |*v| v.* = rand.float(f32);

    // Warmup
    mm.zig_mm(a.ptr, b.ptr, c.ptr, m, n, k);

    var total_time_ns: u64 = 0;

    for (0..iterations) |_| {
        const start = Io.Clock.awake.now(io);
        mm.zig_mm(a.ptr, b.ptr, c.ptr, m, n, k);
        const duration = start.untilNow(io, .awake);
        total_time_ns += @intCast(duration.toNanoseconds());
    }

    const avg_time_ns = total_time_ns / iterations;
    const avg_time_ms = @as(f64, @floatFromInt(avg_time_ns)) / 1_000_000.0;

    const flops = 2 * m * n * k;
    const gflops = (@as(f64, @floatFromInt(flops)) / (@as(f64, @floatFromInt(avg_time_ns)) / 1_000_000_000.0)) / 1_000_000_000.0;

    std.debug.print("Matrix size: [{d}x{d}]x[{d}x{d}] | Avg: {d:.3} ms | {d:.2} GFLOPS\n", .{ m, k, k, n, avg_time_ms, gflops });
}
