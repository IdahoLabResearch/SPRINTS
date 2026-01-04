import torch


class IntervalTensor:
    def __init__(self, lower, upper):
        if not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor):
            raise TypeError("Lower and upper bounds must be PyTorch Tensors.")
        if lower.shape != upper.shape:
            raise ValueError("Lower and upper bound tensors must have the same shape.")
        if torch.any(lower > upper):
            raise ValueError("Lower bounds must be less than or equal to upper bounds.")

        self.lower = lower
        self.upper = upper

    def __repr__(self):
        return f"IntervalTensor(lower={self.lower}, upper={self.upper})"

        # Inside the IntervalTensor class

    def __add__(self, other):
        if isinstance(other, IntervalTensor):
            return IntervalTensor(self.lower + other.lower, self.upper + other.upper)
        elif isinstance(other, (int, float, torch.Tensor)):
            return IntervalTensor(self.lower + other, self.upper + other)
        else:
            return NotImplemented

    def __sub__(self, other):
        if isinstance(other, IntervalTensor):
            return IntervalTensor(self.lower - other.lower, self.upper - other.upper)
        elif isinstance(other, (int, float, torch.Tensor)):
            return IntervalTensor(self.lower - other, self.upper - other)
        else:
            return NotImplemented

    def __mul__(self, other):
        if isinstance(other, IntervalTensor):
            # Implement interval multiplication logic
            # This is more complex than addition/subtraction
            # Consider all four products: lower*lower, lower*upper, upper*lower, upper*upper
            # And take min/max for the new lower/upper bounds
            ll = self.lower * other.lower
            lu = self.lower * other.upper
            ul = self.upper * other.lower
            uu = self.upper * other.upper
            new_lower = torch.min(torch.min(ll, lu), torch.min(ul, uu))
            new_upper = torch.max(torch.max(ll, lu), torch.max(ul, uu))
            return IntervalTensor(new_lower, new_upper)
        elif isinstance(other, (int, float, torch.Tensor)):
            # Handle scalar multiplication
            if torch.all(other >= 0):
                return IntervalTensor(self.lower * other, self.upper * other)
            else:  # other < 0
                return IntervalTensor(self.upper * other, self.lower * other)
        else:
            return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, IntervalTensor):
            # Implement interval division logic
            # This is more complex than addition/subtraction
            # Consider all four products: lower*lower, lower*upper, upper*lower, upper*upper
            # And take min/max for the new lower/upper bounds
            ll = self.lower * other.lower
            lu = self.lower * other.upper
            ul = self.upper * other.lower
            uu = self.upper * other.upper
            new_lower = torch.min(torch.min(ll, lu), torch.min(ul, uu))
            new_upper = torch.max(torch.max(ll, lu), torch.max(ul, uu))
            return IntervalTensor(new_lower, new_upper)
        elif isinstance(other, (int, float, torch.Tensor)):
            # Handle scalar multiplication
            if torch.all(other >= 0):
                return IntervalTensor(self.lower * other, self.upper * other)
            else:  # other < 0
                return IntervalTensor(self.upper * other, self.lower * other)
        else:
            return NotImplemented

    # ... other methods for arithmetic operations
