"""Minimal GoPro GPMF parser: pull ACCL / GYRO samples out of a raw gpmd stream.

usage (lib): read_imu(path) -> {"ACCL": (N,3) float m/s^2, "GYRO": (N,3) rad/s}
KLV layout: 4-byte FourCC, 1-byte type, 1-byte struct size, 2-byte repeat (BE),
payload padded to 4 bytes; type 0 = nested container. SCAL precedes the data.
"""
import struct

import numpy as np

TYPES = {"s": ">i2", "S": ">u2", "l": ">i4", "L": ">u4", "f": ">f4", "b": "i1", "B": "u1"}


def _walk(buf, out, scal=None):
    i = 0
    while i + 8 <= len(buf):
        key = buf[i:i + 4].decode("latin1")
        typ, size, rep = chr(buf[i + 4]), buf[i + 5], struct.unpack(">H", buf[i + 6:i + 8])[0]
        n = size * rep
        payload = buf[i + 8:i + 8 + n]
        if buf[i + 4] == 0:
            _walk(payload, out)
        elif key == "SCAL" and typ in TYPES:
            scal = np.frombuffer(payload, TYPES[typ]).astype(float)
        elif key in ("ACCL", "GYRO") and typ in TYPES:
            d = np.frombuffer(payload, TYPES[typ]).astype(float).reshape(rep, -1)
            out.setdefault(key, []).append(d / (scal if scal is not None else 1.0))
        i += 8 + ((n + 3) & ~3)
    return out


def read_imu(path):
    out = _walk(open(path, "rb").read(), {})
    return {k: np.concatenate(v) for k, v in out.items()}
