# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate 1,000 synthetic 128x128 grayscale PNGs in three flat site folders.

Use the standard library so both evaluation arms can create the same inputs
before the agent checks the image loader. No patient data is used.
"""

import math
import random
import struct
import zlib
from pathlib import Path

# (count, exposure offset, per-image exposure jitter, pixel noise stddev)
SITE_PROFILES = {
    "site-1": (450, -12.0, 8.0, 7.0),
    "site-2": (350, 20.0, 6.0, 4.0),
    "site-3": (200, -26.0, 12.0, 11.0),
}


def png_bytes(pixels: list[list[int]]) -> bytes:
    """Encode 8-bit grayscale rows as a PNG (pure stdlib, deterministic)."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    height, width = len(pixels), len(pixels[0])
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit grayscale
    raw = b"".join(b"\x00" + bytes(row) for row in pixels)  # filter 0 per scanline
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def synthesize_image(size: int, exposure: float, noise: float, rng: random.Random) -> list[list[int]]:
    """One synthetic chest radiograph with varying geometry, exposure and noise."""

    shift_x = rng.uniform(-0.06, 0.06)
    shift_y = rng.uniform(-0.05, 0.05)
    torso_rx = rng.uniform(0.78, 0.92)
    torso_ry = rng.uniform(0.88, 1.00)
    lung_rx = torso_rx * rng.uniform(0.33, 0.40)
    lung_ry = torso_ry * rng.uniform(0.50, 0.62)
    lung_dx = torso_rx * rng.uniform(0.42, 0.50)
    spine_width = rng.uniform(0.14, 0.20)
    rib_freq = rng.uniform(9.0, 12.0)
    rib_phase = rng.uniform(0.0, 2.0 * math.pi)

    rows = []
    for j in range(size):
        y = (2.0 * j / (size - 1)) - 1.0 - shift_y
        row = []
        for i in range(size):
            x = (2.0 * i / (size - 1)) - 1.0 - shift_x
            torso = (x / torso_rx) ** 2 + (y / torso_ry) ** 2
            if torso >= 1.0:
                value = 16.0  # air: near-black background
            else:
                # soft tissue, brightening toward the central mediastinum/spine
                value = 118.0 + 72.0 * math.exp(-((x / spine_width) ** 2))
                for side in (-1.0, 1.0):
                    lung = ((x - side * lung_dx) / lung_rx) ** 2 + ((y + 0.05) / lung_ry) ** 2
                    if lung < 1.0:
                        field = math.sqrt(1.0 - lung)
                        value -= 78.0 * field  # radiolucent lung field
                        # ribs: brighter bands crossing the lung field
                        value += 20.0 * field * max(0.0, math.sin(rib_freq * y + rib_phase)) ** 2
                value *= 1.0 - 0.18 * (x * x + y * y)  # vignette
            value += exposure + rng.gauss(0.0, noise)
            row.append(max(0, min(255, int(round(value)))))
        rows.append(row)
    return rows


def main() -> None:
    rng = random.Random(20260709)
    root = Path("image_stats")
    root.mkdir()
    for site, (count, offset, jitter, noise) in SITE_PROFILES.items():
        site_dir = root / site
        site_dir.mkdir()
        for index in range(count):
            pixels = synthesize_image(128, rng.gauss(offset, jitter), noise, rng)
            (site_dir / f"img_{index:05d}.png").write_bytes(png_bytes(pixels))
    print(f"Generated synthetic grayscale PNGs under {root}/")


if __name__ == "__main__":
    main()
