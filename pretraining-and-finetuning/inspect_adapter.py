import os
import sys

# 第5章のスクリプトにある、ヘッダーを読む関数をそのまま使う
sys.path.insert(0, "model-files")
from inspect_safetensors import read_header  # noqa: E402

PATH = "models/gpt2-lora/adapter_model.safetensors"


def main() -> None:
    length, header = read_header(PATH)
    header.pop("__metadata__", None)
    print("ファイルサイズ:", f"{os.path.getsize(PATH):,}")
    print("ヘッダーの長さ:", length, " テンソルの数:", len(header))
    total = 0
    for name, info in header.items():
        rows, columns = info["shape"]
        total += rows * columns
        if ".h.0." in name:
            print(f"  {name}\n    {info['dtype']} {info['shape']}")
    print("要素数の合計:", f"{total:,}", " × 4 =", f"{total * 4:,}", "バイト")


if __name__ == "__main__":
    main()
