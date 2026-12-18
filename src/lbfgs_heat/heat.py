"""1D transient heat conduction in a rod: exact solution, scaling and data sets."""

# The physical problem, the heat equation in a thin rod:
#     ∂T/∂t = D · ∂²T/∂x²            D = thermal diffusivity
#     T(0, t) = T(L, t) = 20 °C      both ends are held at 20 °C
#     T(x, 0) = 20 + 60·sin(πx/L)    warm in the middle at the start (80 °C at the centre)
# This case has an exact formula, so we can create perfect training data and measure the true error
# of the network. The network itself never sees the formula, only the points computed from it.
import math
from dataclasses import dataclass

import torch


# frozen=True: the values cannot be changed by accident after the object has been created.
@dataclass(frozen=True)
class Rod:
    length: float = 0.5  # m
    diffusivity: float = 1e-4  # m^2/s
    t_end: float = 600.0  # s
    boundary_temp: float = 20.0  # °C, both ends
    amplitude: float = 60.0  # °C, initial bump above the boundary temperature

    @property
    def decay_rate(self) -> float:
        """Exponential decay rate D·π²/L² of the sine mode (1/s)."""
        # Equals 1e-4·π²/0.25 ≈ 0.00395 per second with the default values.
        return self.diffusivity * math.pi**2 / self.length**2


def exact_temperature(x: torch.Tensor, t: torch.Tensor, rod: Rod) -> torch.Tensor:
    """T(x,t) = T_b + A·sin(πx/L)·exp(-Dπ²t/L²)."""
    # The sine gives the shape along the rod and the exponential makes it fade with time.
    # The formula works on whole tensors, so thousands of points are computed in one call.
    return rod.boundary_temp + rod.amplitude * torch.sin(math.pi * x / rod.length) * torch.exp(-rod.decay_rate * t)


def exact_cooling_time(target_temp: float, rod: Rod) -> float:
    """Time (s) at which the rod centre reaches target_temp."""
    # At the centre sin(π/2) = 1, so T = T_b + A·exp(-rate·t). Solving for t gives this line.
    # For 30 °C: t = ln(6) / 0.00395 ≈ 453.9 s, the number that the trained networks must find.
    return -math.log((target_temp - rod.boundary_temp) / rod.amplitude) / rod.decay_rate


# Why scaling matters: x goes from 0 to 0.5 but t goes from 0 to 600. Without scaling, the loss is far
# more sensitive to some weights than to others (large condition number), and t = 600 saturates tanh.
@dataclass(frozen=True)
class Scaler:
    """Maps physical (x, t, T) to the network's input/output ranges and back.

    Inputs go to [-1, 1] (or stay raw when scale_inputs=False, used as a failure case).
    Temperature goes to (T - T_b) / A, which lies in [0, 1].
    """

    rod: Rod
    scale_inputs: bool = True

    def inputs(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Two 1D tensors (x in m, t in s) -> one (n, 2) tensor, one row per point."""
        # [0, L] -> [0, 2] -> [-1, 1], and the same for the time.
        if self.scale_inputs:
            x = 2 * x / self.rod.length - 1
            t = 2 * t / self.rod.t_end - 1
        # dim=1 puts x and t side by side as the two columns.
        return torch.stack([x, t], dim=1)

    def target(self, temp: torch.Tensor) -> torch.Tensor:
        """°C -> scaled temperature. unsqueeze(1) changes the shape (n,) into (n, 1), like the network output."""
        return ((temp - self.rod.boundary_temp) / self.rod.amplitude).unsqueeze(1)

    def temperature(self, y: torch.Tensor) -> torch.Tensor:
        """Network output -> °C. The exact inverse of target()."""
        return self.rod.boundary_temp + self.rod.amplitude * y.squeeze(1)


@dataclass
class Dataset:
    """One set of points with everything that the training and the tests need."""

    x: torch.Tensor  # m
    t: torch.Tensor  # s
    temp: torch.Tensor  # °C, possibly noisy (what the network is trained on)
    true_temp: torch.Tensor  # °C, noise free
    inputs: torch.Tensor  # scaled network inputs, shape (n, 2)
    targets: torch.Tensor  # scaled network targets, shape (n, 1)

    def __len__(self) -> int:
        """Lets us write len(data) for the number of points."""
        return len(self.x)


def _build(x, t, scaler: Scaler, noise_std: float, gen: torch.Generator) -> Dataset:
    """Compute the temperatures at the points (x, t), add noise if asked, and scale everything."""
    # true_temp is always kept without noise: it is what the final error is measured against.
    true_temp = exact_temperature(x, t, scaler.rod)
    temp = true_temp + noise_std * torch.randn(len(x), generator=gen) if noise_std > 0 else true_temp.clone()
    return Dataset(x, t, temp, true_temp, scaler.inputs(x, t), scaler.target(temp))


def random_points(n: int, scaler: Scaler, gen: torch.Generator, noise_std: float = 0.0) -> Dataset:
    """n points drawn uniformly at random over the whole rod and the whole time window."""
    rod = scaler.rod
    # torch.rand gives numbers in [0, 1), which are stretched to [0, L) and [0, t_end).
    x = rod.length * torch.rand(n, generator=gen)
    t = rod.t_end * torch.rand(n, generator=gen)
    return _build(x, t, scaler, noise_std, gen)


def grid_points(scaler: Scaler, nx: int = 101, nt: int = 61) -> Dataset:
    """A regular grid of nx × nt points: 101 × 61 = 6161 by default (every 0.5 cm and every 10 s)."""
    rod = scaler.rod
    # meshgrid makes every combination (position, time). reshape(-1) then flattens it to a list of points.
    xx, tt = torch.meshgrid(torch.linspace(0, rod.length, nx), torch.linspace(0, rod.t_end, nt), indexing="ij")
    return _build(xx.reshape(-1), tt.reshape(-1), scaler, 0.0, torch.Generator())


def make_splits(
    rod: Rod = Rod(),
    n_train: int = 1000,
    n_val: int = 200,
    noise_std: float = 0.0,
    seed: int = 0,
    scale_inputs: bool = True,
) -> tuple[Dataset, Dataset, Dataset, Scaler]:
    """Random train/validation points and a uniform test grid.

    Noise (°C) is added to the training temperatures only; validation and test stay exact.
    """
    # A private random generator: the same seed always gives the same points.
    scaler = Scaler(rod, scale_inputs)
    gen = torch.Generator().manual_seed(seed)
    # train: used to compute the loss. val: used only to choose the GD step in E02.
    # test: never used for training or for choosing the GD step, only to measure the final error.
    train = random_points(n_train, scaler, gen, noise_std)
    val = random_points(n_val, scaler, gen)
    test = grid_points(scaler)
    return train, val, test, scaler
