N = 4096

# GPT-2 small の1層にある、掛け算に使う行列の形（第4章）
LAYER_MATRICES = [(768, 2304), (768, 768), (768, 3072), (3072, 768)]
LAYERS = 12
OUTPUT = (768, 50257)  # 語彙への点数を出す表


def main() -> None:
    # 結果の1マスごとに、N 回掛けて、N-1 回足す
    print(f"{N}×{N} どうしの掛け算1回")
    print(f"  掛け算: {N * N * N:,} 回")
    print(f"  足し算: {N * N * (N - 1):,} 回")

    per_layer = sum(rows * cols for rows, cols in LAYER_MATRICES)
    total = per_layer * LAYERS + OUTPUT[0] * OUTPUT[1]
    print("GPT-2 small の重みの行列による掛け算（1トークンあたり）")
    print(f"  1層: {per_layer:,} 回")
    print(f"  12層と出力: {total:,} 回")


if __name__ == "__main__":
    main()
