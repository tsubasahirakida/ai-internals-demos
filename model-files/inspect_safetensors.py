import json
import os
import struct

PATH = "models/gpt2/model.safetensors"


def read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        # 先頭の8バイト: ヘッダーの長さ(リトルエンディアンの符号なし64bit整数)
        (length,) = struct.unpack("<Q", f.read(8))
        # 続く length バイト: JSON
        return length, json.loads(f.read(length))


def main() -> None:
    length, header = read_header(PATH)
    metadata = header.pop("__metadata__", None)
    tensors = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])

    print("ヘッダーの長さ:", length)
    print("__metadata__:", metadata)
    print("テンソルの数:", len(tensors))
    print()
    for name, info in tensors[:5]:
        print(name, info["dtype"], info["shape"], info["data_offsets"])
    print("...")
    print("wte.weight", header["wte.weight"])
    print()

    # データ部に隙間や重なりがないかを確かめる
    end = 0
    for _, info in tensors:
        begin, next_end = info["data_offsets"]
        assert begin == end, "隙間か重なりがある"
        end = next_end

    print("データ部の長さ:", end)
    print(f"8 + {length} + {end} = {8 + length + end}")
    print("ファイルサイズ:", os.path.getsize(PATH))


if __name__ == "__main__":
    main()
