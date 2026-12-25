import collections
import math
import os
import struct
from typing import Any, BinaryIO

PATH = "models/smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf"
# メタデータの値の型番号 -> struct の書式（8 は文字列、9 は配列）
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# テンソルの型番号 -> (名前, 1ブロックの数値の個数, 1ブロックのバイト数)
TYPES = {0: ("F32", 1, 4), 6: ("Q5_0", 32, 22), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210)}


def read(f: BinaryIO, fmt: str) -> Any:
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def read_string(f: BinaryIO) -> str:
    return f.read(read(f, "Q")).decode("utf-8")  # 長さ(8バイト) + 中身


def read_value(f: BinaryIO, kind: int) -> Any:
    if kind == 8:
        return read_string(f)
    if kind == 9:
        item_kind, count = read(f, "I"), read(f, "Q")
        return [read_value(f, item_kind) for _ in range(count)]
    return read(f, SCALARS[kind])


def read_gguf(path: str) -> tuple[dict, list, int]:
    with open(path, "rb") as f:
        magic, version = f.read(4), read(f, "I")
        tensor_count, kv_count = read(f, "Q"), read(f, "Q")
        meta = {"magic": magic, "version": version}
        for _ in range(kv_count):
            key = read_string(f)
            meta[key] = read_value(f, read(f, "I"))
        tensors = []
        for _ in range(tensor_count):
            name = read_string(f)
            shape = [read(f, "Q") for _ in range(read(f, "I"))]
            tensors.append((name, shape, read(f, "I"), read(f, "Q")))
        align = meta.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
    return meta, tensors, data_start


def main() -> None:
    meta, tensors, data_start = read_gguf(PATH)
    for key, value in meta.items():
        if isinstance(value, list):
            value = f"[{len(value)}件] {value[:4]}"
        print(f"{key} = {repr(value)[:70]}")

    print(f"\nテンソルの数: {len(tensors)}  数値の列の始まり: {data_start}")
    for name, shape, kind, offset in tensors[:6]:
        print(f"  {name} {TYPES[kind][0]} {shape} offset={offset}")

    print("\n型ごとの集計")
    stats = collections.defaultdict(lambda: [0, 0, 0])
    for _, shape, kind, _ in tensors:
        _, block, size = TYPES[kind]
        n = math.prod(shape)
        stats[kind] = [a + b for a, b in zip(stats[kind], (1, n, n // block * size))]
    for kind, (count, n, size) in sorted(stats.items()):
        print(f"  {TYPES[kind][0]:5} {count:3}個  数値 {n:>11,}  {size:>11,} バイト  1個あたり {size * 8 / n:.2f} ビット")
    total_n = sum(s[1] for s in stats.values())
    total = sum(s[2] for s in stats.values())
    print(f"  合計  {len(tensors)}個  数値 {total_n:>11,}  {total:>11,} バイト  1個あたり {total * 8 / total_n:.2f} ビット")
    print(f"\n{data_start} + {total} = {data_start + total}")
    print("ファイルサイズ:", os.path.getsize(PATH))


if __name__ == "__main__":
    main()
