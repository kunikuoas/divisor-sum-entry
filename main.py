#!/usr/bin/env python3
"""Divisor Sum Sprint: fastest Python.

Reads N then N integers X (2..2^62-1) from the single file in /input
(<id>.in) and writes sigma(X), the sum of all positive divisors, one
per line to /output/<id>.out.

Speed plan: strip small prime factors by trial division, test what is
left with deterministic Miller-Rabin for 64-bit integers, and split
hard composites with Pollard-Brent using batched gcd. Sigma is then
built multiplicatively from the factorisation, in exact integers.
"""

import glob
import os
import sys
from math import gcd, isqrt

# Deterministic Miller-Rabin bases for n < 2^64.
BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i, ok in enumerate(sieve) if ok]


SMALL = small_primes()


def is_prime(n):
    if n < 2:
        return False
    for p in BASES:
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Batch 128 steps per gcd: gcd dominates Pollard's inner loop.
    y, c, m = 2, 1, 128
    while True:
        g, r, q = 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g
        # Degenerate polynomial for this n: retry with fresh constants.
        y, c = y + 1, c + 1


def factor(n, out):
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    d = pollard_brent(n)
    factor(d, out)
    factor(n // d, out)


def sigma(x):
    result = 1
    n = x
    for p in SMALL:
        if p * p > n:
            break
        if n % p == 0:
            term, power = 1, 1
            while n % p == 0:
                n //= p
                power *= p
                term += power
            result *= term
        if n == 1:
            return result
    if n == 1:
        return result
    # Perfect square of a prime is common among the hard cases; catch
    # it before Pollard so semiprime squares cost one isqrt.
    root = isqrt(n)
    if root * root == n and is_prime(root):
        return result * (1 + root + n)
    factors = []
    factor(n, factors)
    factors.sort()
    i = 0
    while i < len(factors):
        p = factors[i]
        term, power = 1, 1
        while i < len(factors) and factors[i] == p:
            power *= p
            term += power
            i += 1
        result *= term
    return result


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        with open(inputs[0], "rb") as fh:
            data = fh.read().split()
        stem = os.path.splitext(os.path.basename(inputs[0]))[0]
        out_path = os.path.join(
            os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), stem + ".out"
        )
    else:  # local runs: stdin in, stdout out
        data = sys.stdin.buffer.read().split()
        out_path = None
    if not data:
        return
    nums = [int(tok) for tok in data]
    cases = nums[1 : 1 + nums[0]] if len(nums) > 1 else nums
    lines = "\n".join(str(sigma(x)) for x in cases) + "\n"
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(lines)
    else:
        sys.stdout.write(lines)


if __name__ == "__main__":
    main()
