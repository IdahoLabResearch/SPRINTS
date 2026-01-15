import torch


class IntervalTensor:
  """Interval-valued tensor with outward-rounded arithmetic in float64."""
  def __init__(self, lower, upper):
    if not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor):
      raise TypeError("Lower and upper bounds must be PyTorch Tensors.")
    if lower.shape != upper.shape:
      raise ValueError("Lower and upper bound tensors must have the same shape.")
    if lower.dtype != torch.float64:
      lower = lower.to(dtype=torch.float64)
    if upper.dtype != torch.float64:
      upper = upper.to(dtype=torch.float64)
    if torch.any(lower > upper):
      raise ValueError("Lower bounds must be less than or equal to upper bounds.")

    self.lower = lower
    self.upper = upper

  @staticmethod
  def _inflate(lower, upper):
    # do we need this? If so, why?
    lower_inf = torch.nextafter(lower, torch.full_like(lower, float("-inf")))
    upper_inf = torch.nextafter(upper, torch.full_like(upper, float("inf")))
    return lower_inf, upper_inf

  @staticmethod
  def _reciprocal_interval(lower, upper):
    zero_crossing = (lower <= 0) & (upper >= 0)
    reciprocal_lower = torch.reciprocal(lower)
    reciprocal_upper = torch.reciprocal(upper)
    new_lower = torch.minimum(reciprocal_lower, reciprocal_upper)
    new_upper = torch.maximum(reciprocal_lower, reciprocal_upper)
    neg_inf = torch.full_like(new_lower, float("-inf"))
    pos_inf = torch.full_like(new_upper, float("inf"))
    new_lower = torch.where(zero_crossing, neg_inf, new_lower)
    new_upper = torch.where(zero_crossing, pos_inf, new_upper)
    return IntervalTensor._inflate(new_lower, new_upper)

  def __repr__(self):
    return f"IntervalTensor(lower={self.lower}, upper={self.upper})"

    # Inside the IntervalTensor class

  def __add__(self, other):
    if isinstance(other, IntervalTensor):
      new_lower = self.lower + other.lower
      new_upper = self.upper + other.upper
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(new_lower, new_upper)
    elif isinstance(other, (int, float, torch.Tensor)):
      new_lower = self.lower + other
      new_upper = self.upper + other
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(new_lower, new_upper)
    else:
      return NotImplemented

  def __sub__(self, other):
    if isinstance(other, IntervalTensor):
      new_lower = self.lower - other.upper
      new_upper = self.upper - other.lower
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(torch.min(new_lower, new_upper), torch.max(new_lower, new_upper))
    elif isinstance(other, (int, float, torch.Tensor)):
      new_lower = self.lower - other
      new_upper = self.upper - other
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(torch.min(new_lower, new_upper), torch.max(new_lower, new_upper))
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
      # the above could potentially be optimized by stacking and rowwise min
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(new_lower, new_upper)
    elif isinstance(other, (int, float, torch.Tensor)):
      other_tensor = other
      if not isinstance(other, torch.Tensor):
        other_tensor = torch.tensor(other, dtype=self.lower.dtype, device=self.lower.device)
      ll = self.lower * other_tensor
      uu = self.upper * other_tensor
      new_lower = torch.minimum(ll, uu)
      new_upper = torch.maximum(ll, uu)
      new_lower, new_upper = self._inflate(new_lower, new_upper)
      return IntervalTensor(new_lower, new_upper)
    else:
      return NotImplemented

  def __truediv__(self, other):
    if isinstance(other, IntervalTensor):
      reciprocal_lower, reciprocal_upper = self._reciprocal_interval(other.lower, other.upper)
      return self * IntervalTensor(reciprocal_lower, reciprocal_upper)
    elif isinstance(other, (int, float, torch.Tensor)):
      other_tensor = other
      if not isinstance(other, torch.Tensor):
        other_tensor = torch.tensor(other, dtype=self.lower.dtype, device=self.lower.device)
      reciprocal_lower, reciprocal_upper = self._reciprocal_interval(other_tensor, other_tensor)
      return self * IntervalTensor(reciprocal_lower, reciprocal_upper)
    else:
      return NotImplemented

  def __abs__(self):
    ll = torch.min(torch.abs(self.lower), torch.abs(self.upper))
    uu = torch.max(torch.abs(self.lower), torch.abs(self.upper))
    ll, uu = self._inflate(ll, uu)
    return IntervalTensor(ll, uu)
  # ... other methods for arithmetic operations


# also figure out how to add float + IntervalTensor (above we implement IntervalTensor + float (l. 51))

# also make lower and upper two columns in one tensor and select the columns using slicing
