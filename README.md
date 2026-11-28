# Tridiagonal Condition Numbers in O(n)

Python/NumPy implementation of Dhillon’s (1998) three NRMINV variants for computing the 1-norm condition number of a tridiagonal matrix in linear time without forming its inverse. The variants cover the core recurrence, zero and infinite pivot handling, and 2×2 block pivoting.

## Quick start

```bash
pip install -r requirements.txt
python nrminv.py
```

## Benchmarks

- Relative error around `1e-15` against NumPy dense inversion across nine matrix classes.
- Passed stress tests with pivots as small as `1e-306`.
- Measured runtime scaled as $O(n^{1.02})$, with a 158× speedup over dense inversion at $n=3200$.

