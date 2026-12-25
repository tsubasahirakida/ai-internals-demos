import os
import struct
import sys

# 第5章のスクリプトにある、ヘッダーを読む関数をそのまま使う
sys.path.insert(0, "model-files")
from inspect_safetensors import read_header  # noqa: E402

BEFORE = "models/tiny/step0/model.safetensors"
AFTER = "models/tiny/step300/model.safetensors"
NAME = "transformer.wte.weight"


def read_values(path: str, name: str, count: int) -> tuple[float, ...]:
    length, header = read_header(path)
    with open(path, "rb") as f:
        f.seek(8 + length + header[name]["data_offsets"][0])
        return struct.unpack(f"<{count}f", f.read(count * 4))


def main() -> None:
    for path in [BEFORE, AFTER]:
        length, header = read_header(path)
        header.pop("__metadata__", None)
        print(f"{path}: {os.path.getsize(path):,} バイト、"
              f"ヘッダー {length} バイト、テンソル {len(header)} 個")

    _, before = read_header(BEFORE)
    _, after = read_header(AFTER)
    print("名前・型・形・位置がすべて同じ:", before == after)
    for name, info in sorted(after.items()):
        if name != "__metadata__" and (".h.0." in name or ".h." not in name):
            print(f"  {name:36} {info['shape']}")

    print(f"\n{NAME} の先頭4個")
    for path in [BEFORE, AFTER]:
        print("  ", " ".join(f"{v: .6f}" for v in read_values(path, NAME, 4)))

    with open(BEFORE, "rb") as f1, open(AFTER, "rb") as f2:
        a, b = f1.read(), f2.read()
    header_size = 8 + read_header(BEFORE)[0]
    diff_header = sum(x != y for x, y in zip(a[:header_size], b[:header_size]))
    diff_data = sum(x != y for x, y in zip(a[header_size:], b[header_size:]))
    print(f"\n違うバイト: ヘッダー部 {diff_header:,}、数値の部分 {diff_data:,}"
          f" / {len(a) - header_size:,}")


if __name__ == "__main__":
    main()
