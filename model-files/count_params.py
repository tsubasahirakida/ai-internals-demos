import json
import math
import struct

PATH = "models/gpt2/model.safetensors"


def main() -> None:
    with open(PATH, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)

    # 要素数 = 形の数字をすべて掛けた値
    counts = {name: math.prod(info["shape"]) for name, info in header.items()}
    # h.0.attn.bias から h.11.attn.bias は、学習しないマスク
    masks = {name: n for name, n in counts.items() if name.endswith(".attn.bias")}

    total = sum(counts.values())
    mask_total = sum(masks.values())
    print("全テンソルの要素数:", f"{total:,}")
    print("マスクの数:", len(masks), "形:", header["h.0.attn.bias"]["shape"])
    print("マスクの要素数:", f"{mask_total:,}")
    print("引いた残り:", f"{total - mask_total:,}")
    print("残り × 4 バイト:", f"{(total - mask_total) * 4:,}")
    print("dtype の種類:", {info["dtype"] for info in header.values()})


if __name__ == "__main__":
    main()
