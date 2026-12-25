import statistics
import time

import torch

SIZES = [64, 512, 2048, 4096]
REPEAT = 9


def measure(n: int, device: str) -> float:
    # n×n どうしの掛け算にかかる時間（秒）の中央値を返す
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    times = []
    for _ in range(REPEAT + 1):
        start = time.perf_counter()
        a @ b
        if device == "mps":
            torch.mps.synchronize()  # GPU の計算が終わるまで待つ
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])  # 1回目は準備の時間が入るので除く


def main() -> None:
    if not torch.backends.mps.is_available():
        raise SystemExit("この環境では MPS が使えません")
    print(f"CPU のスレッド数: {torch.get_num_threads()}")
    print(f"{'n':>5} {'CPU':>10} {'GPU(MPS)':>10} {'CPU/GPU':>8}")
    for n in SIZES:
        cpu = measure(n, "cpu")
        mps = measure(n, "mps")
        print(f"{n:>5} {cpu * 1000:>8.2f}ms {mps * 1000:>8.2f}ms {cpu / mps:>7.1f}倍")


if __name__ == "__main__":
    main()
