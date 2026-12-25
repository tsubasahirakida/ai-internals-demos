import os
import pickle
import pickletools

import torch

OUT = "models/tiny/pickle"


class Surprise:
    # pickle は、オブジェクトを「呼ぶ関数と引数」の形で保存できる。
    # ここでは無害な print を指定する
    def __reduce__(self):
        return (print, ("このファイルを読み込んだだけで、print が実行されました",))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/surprise.pt"
    torch.save(Surprise(), path)  # 保存の時点では print は実行されない

    print("--- pickle の命令")
    pickletools.dis(pickle.dumps(Surprise(), protocol=2))

    print("--- pickle.loads で読む")
    pickle.loads(pickle.dumps(Surprise()))

    print("--- torch.load(weights_only=False) で読む")
    torch.load(path, weights_only=False)

    print("--- torch.load(既定は weights_only=True) で読む")
    try:
        torch.load(path)
    except pickle.UnpicklingError as error:
        print(type(error).__name__)
        print(str(error))


if __name__ == "__main__":
    main()
