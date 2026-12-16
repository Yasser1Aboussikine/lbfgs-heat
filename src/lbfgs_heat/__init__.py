import torch


def setup_torch(threads: int = 1) -> None:
    """Use double precision and a fixed thread count so runs and timings are reproducible."""
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
