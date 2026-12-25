import torch

PATH = "models/tiny/checkpoints/step-100/optimizer.pt"


def main() -> None:
    state = torch.load(PATH)["state"]
    print("重みのテンソルの数:", len(state))
    print("state[0](wte.weight の分):")
    for name, value in state[0].items():
        print(f"  {name:11} 形 {tuple(value.shape)}  {value.dtype}")


if __name__ == "__main__":
    main()
