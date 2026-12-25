from collections import Counter

TEXT = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
STEPS = 10


def merge(word: list[str], pair: tuple[str, str]) -> list[str]:
    # word の中で隣り合う pair を1つにまとめる
    merged = []
    i = 0
    while i < len(word):
        if tuple(word[i : i + 2]) == pair:
            merged.append(word[i] + word[i + 1])
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return merged


def main() -> None:
    # 単語を1文字ずつに分ける（英字だけなので、1文字 = 1バイト）
    words = [list(w) for w in TEXT.split()]
    vocab = sorted({ch for word in words for ch in word})
    merges = []
    print(f"最初の語彙: {len(vocab)} 件 {vocab}")

    for step in range(1, STEPS + 1):
        pairs = Counter(pair for word in words for pair in zip(word, word[1:]))
        best, count = pairs.most_common(1)[0]
        words = [merge(word, best) for word in words]
        merges.append(best)
        vocab.append(best[0] + best[1])
        print(f"{step:2}回目: {best[0]!r} + {best[1]!r}（{count}回出現） -> 語彙 {len(vocab)} 件")

    print("\n学習していない単語を、覚えた順にまとめて分割する")
    for text in ["lowest", "newer", "slowly"]:
        word = list(text)
        for pair in merges:
            word = merge(word, pair)
        print(f"  {text} -> {word}")


if __name__ == "__main__":
    main()
