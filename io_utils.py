"""Dependency-free image writers: 8/16-bit PNG and float32 OpenEXR.

16-bit PNG (normal / height) and float EXR (displacement) matter for a VFX
texture set: 8-bit height maps terrace under displacement and 8-bit normals
band under grazing light.  PIL cannot write 16-bit RGB PNGs and the ComfyUI
venv has no OpenEXR / OpenImageIO, so both are written here with numpy + zlib.
"""
import struct
import zlib

import numpy as np
from PIL import Image


def _chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path, arr, bits=8):
    """arr: H,W (gray) or H,W,3 float 0..1."""
    a = np.clip(np.asarray(arr, dtype=np.float32), 0, 1)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if bits == 8:
        img = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
        img.save(path, compress_level=6)
        return
    H, W = a.shape[:2]
    gray = a.ndim == 2
    v = (a * 65535 + 0.5).astype(">u2")
    rows = v.reshape(H, -1).view(np.uint8)
    raw = np.concatenate([np.zeros((H, 1), np.uint8), rows], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", W, H, 16, 0 if gray else 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(_chunk(b"IEND", b""))


def _attr(name, typ, data):
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data


def write_exr(path, arr):
    """Uncompressed scanline float32 EXR. arr: H,W (-> Y) or H,W,3 (-> R,G,B)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    H, W = a.shape[:2]
    if a.ndim == 2:
        chans = {"Y": a}
    else:
        chans = {"R": a[..., 0], "G": a[..., 1], "B": a[..., 2]}
    names = sorted(chans)
    chlist = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<iiii", 0, 0, W - 1, H - 1)
    header = (b"".join([
        _attr("channels", "chlist", chlist),
        _attr("compression", "compression", b"\0"),
        _attr("dataWindow", "box2i", box),
        _attr("displayWindow", "box2i", box),
        _attr("lineOrder", "lineOrder", b"\0"),
        _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0)),
        _attr("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]) + b"\0")
    magic = struct.pack("<ii", 20000630, 2)
    line_bytes = W * 4 * len(names)
    start = len(magic) + len(header) + 8 * H
    offsets = np.arange(H, dtype=np.uint64) * np.uint64(8 + line_bytes) + np.uint64(start)
    stacked = np.stack([chans[n] for n in names], axis=1).astype("<f4")   # H,C,W
    with open(path, "wb") as f:
        f.write(magic)
        f.write(header)
        f.write(offsets.astype("<u8").tobytes())
        for y in range(H):
            f.write(struct.pack("<ii", y, line_bytes))
            f.write(stacked[y].tobytes())
