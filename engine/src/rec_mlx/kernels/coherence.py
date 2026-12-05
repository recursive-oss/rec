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

    # Rename the buffers' uses, not same-named struct members such as Matrix::w.
    for name in names:
        source = re.sub(rf"(?<![\w.])(?<!->){name}\b", f"rec_c_{name}", source)
    prologue = "".join(f"auto rec_c_{name}=rec_coherent({name});\n" for name in names)
    return _HELPER + rewrite(header), prologue + rewrite(source)
