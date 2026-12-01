const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const lib = b.addLibrary(.{
        .name = "zigtorch",
        .linkage = .dynamic,
        .version = .{ .major = 0, .minor = 1, .patch = 1 },
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api/exports.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });

    const tensor_mod = b.createModule(.{
        .root_source_file = b.path("src/tensor.zig"),
    });
    const mm_mod = b.createModule(.{
        .root_source_file = b.path("src/ops/mm.zig"),
    });
    const add_mod = b.createModule(.{
        .root_source_file = b.path("src/ops/add.zig"),
    });
    const mul_mod = b.createModule(.{
        .root_source_file = b.path("src/ops/mul.zig"),
    });
    const relu_mod = b.createModule(.{
        .root_source_file = b.path("src/ops/relu.zig"),
    });

    tensor_mod.addImport("mm", mm_mod);

    lib.root_module.addImport("mm", mm_mod);
    lib.root_module.addImport("add", add_mod);
    lib.root_module.addImport("mul", mul_mod);
    lib.root_module.addImport("relu", relu_mod);
    lib.root_module.addImport("tensor", tensor_mod);

    lib.root_module.link_libc = true;
    b.installArtifact(lib);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("mm", mm_mod);
    test_mod.addImport("add", add_mod);
    test_mod.addImport("mul", mul_mod);
    test_mod.addImport("relu", relu_mod);
    test_mod.addImport("tensor", tensor_mod);

    const run_tests = b.addTest(.{
        .root_module = test_mod,
    });
    const test_step = b.step("test", "Run Zig tests");
    const run_main_tests = b.addRunArtifact(run_tests);
    test_step.dependOn(&run_main_tests.step);

    const bench_exe = b.addExecutable(.{
        .name = "bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmarks/mm_bench.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    bench_exe.root_module.addImport("mm", mm_mod);

    b.installArtifact(bench_exe);

    const bench_step = b.step("bench", "Run benchmark");
    const run_bench = b.addRunArtifact(bench_exe);
    bench_step.dependOn(&run_bench.step);
}
