#!/usr/bin/env python3
"""Find the smallest even k-smooth grid size >= n_target divisible by ranks."""

import argparse
import math
import sys


def _is_smooth(n: int, primes: tuple[int, ...]) -> bool:
    for p in primes:
        while n % p == 0:
            n //= p
    return n == 1


def next_smooth_grid(
    n_target: int, ranks: int = 1, max_prime: int = 5
) -> int:
    primes = (2, 3, 5) if max_prime == 5 else (2, 3, 5, 7)

    step = math.lcm(2, ranks)
    if not _is_smooth(step, primes):
        raise ValueError(
            f"ranks={ranks} has a prime factor larger than {max_prime}, "
            "so no multiple can be smooth."
        )

    candidate = math.ceil(max(n_target, 1) / step) * step
    while not _is_smooth(candidate, primes):
        candidate += step

    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the smallest even k-smooth FFT grid size >= n_target divisible by ranks."
    )
    parser.add_argument("n_target", type=int, help="Minimum desired grid size.")
    parser.add_argument(
        "ranks",
        type=int,
        nargs="?",
        default=1,
        help="Number of MPI ranks along this dimension (default: 1).",
    )
    parser.add_argument(
        "-p",
        "--max-prime",
        type=int,
        choices=(5, 7),
        default=5,
        help="Largest allowed prime factor: 5 or 7 (default: 5).",
    )
    args = parser.parse_args()

    try:
        print(next_smooth_grid(args.n_target, args.ranks, args.max_prime))
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()