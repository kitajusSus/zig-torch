const std = @import("std");

pub const ops = struct {
    pub const mm = @import("mm");
    pub const add = @import("add");
    pub const mul = @import("mul");
    pub const relu = @import("relu");
};
pub const tensor = @import("tensor");

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(ops);
    std.testing.refAllDecls(ops.mm);
    std.testing.refAllDecls(ops.add);
    std.testing.refAllDecls(ops.mul);
    std.testing.refAllDecls(ops.relu);
    std.testing.refAllDecls(tensor);
}

