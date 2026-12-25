import torch

LEARNING_RATE = 0.02


def main() -> None:
    # 学習する重みは w の1個だけ。x=3 のとき y=6 になる w(正解は 2)を探す
    w = torch.tensor(0.0, requires_grad=True)
    x, y = 3.0, 6.0

    for step in range(1, 11):
        pred = w * x                # ① 予測する
        loss = (pred - y) ** 2      # ② ずれを1つの数値にする
        loss.backward()             # ③ 勾配を求める(結果は w.grad に入る)
        print(
            f"{step:2}回目  w={w.item():.4f}  予測={pred.item():.4f}  "
            f"損失={loss.item():.4f}  勾配={w.grad.item():.4f}"
        )
        with torch.no_grad():
            w -= LEARNING_RATE * w.grad  # ④ 勾配と逆の向きに少し動かす
        w.grad = None               # 次の回のために勾配を消す

    print(f"最後の w: {w.item():.4f}")


if __name__ == "__main__":
    main()
