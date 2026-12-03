"""Two-die Ultra GPUs need coherent(device) on buffers that threadgroups exchange
within a dispatch; device-scope atomics and fences alone leave stale reads (#19,
MSL 4.8)."""

import re

import mlx.core as mx

_HELPER = """
template <typename T> inline coherent(device) device T* rec_coherent(device T* p) {
    return (coherent(device) device T*)p;
}
template <typename T> inline const coherent(device) device T* rec_coherent(const device T* p) {
    return (const coherent(device) device T*)p;
}
template <typename T> inline const constant T* rec_coherent(const constant T* p) { return p; }
template <typename T> inline T rec_coherent(T value) { return value; }
"""
_POINTER = re.compile(r"(?<![\w)])(const\s+)?device\s+(?!atomic)(\w+(?:<[^<>;(){}]*>)?)(\s*)\*")


def needed():
    return mx.device_info()["architecture"].endswith("d")


def transform(header, source, names):
    def rewrite(text):
        return _POINTER.sub(
            lambda m: f"{m.group(1) or ''}coherent(device) device {m.group(2)}{m.group(3)}*", text
        )

    # Rename the kernel's own uses of each buffer argument to its coherent alias. A
    # preprocessor #define would also rewrite member accesses such as `m.w` when a
    # struct field shares the argument's name (test_quantized_projection binds w/s/b),
    # so only standalone identifiers are renamed, never ones after `.`, `->` or `::`.
    body = rewrite(source)
    for name in names:
        body = re.sub(rf"(?<![\w.])(?<!->)(?<!::){re.escape(name)}\b", f"rec_c_{name}", body)
    prologue = "".join(f"auto rec_c_{name}=rec_coherent({name});\n" for name in names)
    return _HELPER + rewrite(header), prologue + body
