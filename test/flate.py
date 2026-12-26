"""Cross-check raw output, streaming output, malformed inputs and limits."""

# SPDX-License-Identifier: AGPL-3.0-or-later
from random import Random
import subprocess
import zlib
import sys

rng = Random(608)
bin = sys.argv[1]
cases = [
    b"",
    b"a" * 3,
    bytes(range(256)) * 70,
    b"hello" * 50000,
    rng.randbytes(70001),
    rng.randbytes(15000) * 300,
    (rng.randbytes(300) + b"abc" * 900) * 2000,
]
count = 0


def check(encoded, limit, data=None):
    global count
    r = subprocess.run([bin, str(limit)], input=encoded, capture_output=True)
    assert r.returncode == int(data is None), (count, r.returncode, limit, len(encoded), r.stderr[:2000])
    if data is not None:
        assert r.stdout == data
    count += 1


for data in cases:
    for level in (0, 1, 6, 9):
        z = zlib.compress(data, level)
        check(z, len(data), data)
        check(z[:-1], len(data))
        check(z[:-1] + bytes([z[-1] ^ 3]), len(data))
        if data:
            check(z, len(data) - 1)
# Adjacent high bytes stress the signed pair sums. Include both sides
# of the SIMD thresholds and a tail after a full reduction block.
for n in (63, 64, 127, 128, 129, 191, 192, 4095, 4096, 4097, 8191, 8192, 8193, 65537):
    data = b"\xff" * n
    encoded = zlib.compress(data)
    check(encoded, n, data)
    check(encoded[:-3] + bytes([encoded[-3] ^ 128]) + encoded[-2:], n)
# Long dynamic blocks, repeated dictionary matches, and stored/fixed
# alternatives. Deliberately include bitstream damage well past the header.
digits = bytes((x % 18) + 40 for x in rng.randbytes(2600000))
blocks = [digits, b"".join(digits[i : i + 4096] * 4 for i in range(0, len(digits), 4096))]
for data in blocks:
    for mode in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FIXED):
        compressor = zlib.compressobj(5, strategy=mode)
        encoded = compressor.compress(data) + compressor.flush()
        check(encoded, len(data), data)
        check(encoded, len(data) - 1)
        check(encoded[:-3], len(data))
        check(encoded[:-1] + bytes([encoded[-1] ^ 3]), len(data))
        pos = len(encoded) // 2
        bad = encoded[:pos] + bytes([encoded[pos] ^ 16]) + encoded[pos + 1 :]
        try:
            actual = zlib.decompress(bad)
        except zlib.error:
            actual = None
        check(bad, len(data), actual)
for data in (
    digits + rng.randbytes(40000),
    digits + b"\xf4" * 62000 + digits,
    (digits[:250000] + b"0" * 22000) * 11,
    (digits[:32761] + b"%%Begin\n") * 320,
):
    encoded = zlib.compress(data)
    check(encoded, len(data), data)
    check(encoded, len(data) - 1)
print(f"{count} decoder checks passed")
