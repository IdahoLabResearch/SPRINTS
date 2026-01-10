import torch
import src.IntervalTensor as IntervalTensor


def main():
    X = IntervalTensor.IntervalTensor(
        torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0])
    )
    Y = IntervalTensor.IntervalTensor(
        torch.tensor([-1.5, -2.0]), torch.tensor([0.5, 0.5])
    )
    Z = X * Y
    print(Z)


if __name__ == "__main__":
    main()
