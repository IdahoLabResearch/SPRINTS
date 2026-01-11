import torch
from interval_analysis import IntervalTensor


def main():
    X = IntervalTensor(torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0]))
    Y = IntervalTensor(torch.tensor([-1.5, -2.0]), torch.tensor([0.5, 0.5]))
    Z = X * Y
    print(Z)


if __name__ == "__main__":
    main()
