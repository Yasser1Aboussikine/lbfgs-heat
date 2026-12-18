import torch


def setup_torch(threads: int = 1) -> None:
    """Use double precision and a fixed thread count so runs and timings are reproducible."""
    # float64 keeps about 16 significant digits. Near the minimum we subtract almost equal gradients
    # (y = g_new - g_old), and float32 (about 7 digits) loses the useful digits there (see experiment E07).
    torch.set_default_dtype(torch.float64)
    # One thread per process: sums are then always done in the same order, and several runs can be
    # launched in parallel without competing for the same cores.
    torch.set_num_threads(threads)
