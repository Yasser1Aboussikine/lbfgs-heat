"""1D transient heat conduction in a rod: exact solution, scaling and data sets."""

import math
from dataclasses import dataclass

import torch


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
        return self.diffusivity * math.pi**2 / self.length**2


def exact_temperature(x: torch.Tensor, t: torch.Tensor, rod: Rod) -> torch.Tensor:
    """T(x,t) = T_b + A·sin(πx/L)·exp(-Dπ²t/L²)."""
    return rod.boundary_temp + rod.amplitude * torch.sin(math.pi * x / rod.length) * torch.exp(-rod.decay_rate * t)


def exact_cooling_time(target_temp: float, rod: Rod) -> float:
    """Time (s) at which the rod centre reaches target_temp."""
    return -math.log((target_temp - rod.boundary_temp) / rod.amplitude) / rod.decay_rate


@dataclass(frozen=True)
class Scaler:
    """Maps physical (x, t, T) to the network's input/output ranges and back.

    Inputs go to [-1, 1] (or stay raw when scale_inputs=False, used as a failure case).
    Temperature goes to (T - T_b) / A, which lies in [0, 1].
    """

    rod: Rod
    scale_inputs: bool = True

    def inputs(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.scale_inputs:
            x = 2 * x / self.rod.length - 1
            t = 2 * t / self.rod.t_end - 1
        return torch.stack([x, t], dim=1)

    def target(self, temp: torch.Tensor) -> torch.Tensor:
        return ((temp - self.rod.boundary_temp) / self.rod.amplitude).unsqueeze(1)

    def temperature(self, y: torch.Tensor) -> torch.Tensor:
        return self.rod.boundary_temp + self.rod.amplitude * y.squeeze(1)


@dataclass
class Dataset:
    x: torch.Tensor  # m
    t: torch.Tensor  # s
    temp: torch.Tensor  # °C, possibly noisy (what the network is trained on)
    true_temp: torch.Tensor  # °C, noise free
    inputs: torch.Tensor  # scaled network inputs, shape (n, 2)
    targets: torch.Tensor  # scaled network targets, shape (n, 1)

    def __len__(self) -> int:
        return len(self.x)


def _build(x, t, scaler: Scaler, noise_std: float, gen: torch.Generator) -> Dataset:
    true_temp = exact_temperature(x, t, scaler.rod)
    temp = true_temp + noise_std * torch.randn(len(x), generator=gen) if noise_std > 0 else true_temp.clone()
    return Dataset(x, t, temp, true_temp, scaler.inputs(x, t), scaler.target(temp))


def random_points(n: int, scaler: Scaler, gen: torch.Generator, noise_std: float = 0.0) -> Dataset:
    rod = scaler.rod
    x = rod.length * torch.rand(n, generator=gen)
    t = rod.t_end * torch.rand(n, generator=gen)
    return _build(x, t, scaler, noise_std, gen)


def grid_points(scaler: Scaler, nx: int = 101, nt: int = 61) -> Dataset:
    rod = scaler.rod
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
    scaler = Scaler(rod, scale_inputs)
    gen = torch.Generator().manual_seed(seed)
    train = random_points(n_train, scaler, gen, noise_std)
    val = random_points(n_val, scaler, gen)
    test = grid_points(scaler)
    return train, val, test, scaler
