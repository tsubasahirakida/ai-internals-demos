from transformers import AutoModelForCausalLM

MODEL_DIR = "models/gpt2"


def show(name: str, shape: list[int], count: int) -> None:
    print(f"{name:36}{str(shape):16}{count:>12,}")


def main() -> None:
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(確認した環境では、これがないと Bus error で落ちた)
    for p in model.parameters():
        p.data = p.data.clone()
    state = model.state_dict()

    # 1層目(h.0)と層の外側だけを表示する。h.1 から h.11 は h.0 と同じ形
    for name, tensor in state.items():
        layers = [f"transformer.h.{i}." for i in range(1, 12)]
        if not name.startswith(tuple(layers)):
            show(name, list(tensor.shape), tensor.numel())

    # parameters() は、共有している重みを1回だけ数える
    total = sum(p.numel() for p in model.parameters())
    wte = state["transformer.wte.weight"].numel()
    wpe = state["transformer.wpe.weight"].numel()
    layer = sum(p.numel() for p in model.transformer.h[0].parameters())
    ln_f = sum(p.numel() for p in model.transformer.ln_f.parameters())

    print()
    print(f"テンソルの数(state_dict): {len(state)}")
    print(f"トークンの表 wte:      {wte:>12,}")
    print(f"位置の表 wpe:          {wpe:>12,}")
    print(f"層1つ分:               {layer:>12,}")
    print(f"層12個分:              {layer * 12:>12,}")
    print(f"最後の正規化 ln_f:     {ln_f:>12,}")
    print(f"合計:                  {total:>12,}")

    same = state["lm_head.weight"].data_ptr() == state["transformer.wte.weight"].data_ptr()
    print("lm_head と wte は同じメモリを使っている:", same)


if __name__ == "__main__":
    main()
