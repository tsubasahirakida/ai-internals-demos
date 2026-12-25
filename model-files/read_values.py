import json
import struct

PATH = "models/gpt2/model.safetensors"
TOKEN_ID = 15496  # "Hello"


def main() -> None:
    with open(PATH, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))

        info = header["wte.weight"]
        columns = info["shape"][1]  # 1行の数値の個数(768)
        data_start = 8 + length
        tensor_start = data_start + info["data_offsets"][0]
        row_start = tensor_start + TOKEN_ID * columns * 4  # fp32 は1個4バイト

        print("データ部の始まり:", data_start)
        print("wte.weight の始まり:", tensor_start)
        print(f"ID {TOKEN_ID} の行の始まり: {row_start} (16進で {row_start:x})")

        # その位置まで移動して、32バイト(4バイト × 8個)だけ読む
        f.seek(row_start)
        raw = f.read(32)

    print("先頭の8個:")
    for i, value in enumerate(struct.unpack("<8f", raw)):
        print(f"  {raw[i * 4:i * 4 + 4].hex(' ')}  ->  {value:.8f}")


if __name__ == "__main__":
    main()
