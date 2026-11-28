import numpy as np


def _setup(a, b, c):
    """1-based padded copies so indices match Dhillon (1998).
    a: diagonal (n), b: subdiagonal (n-1), c: superdiagonal (n-1)."""
    n = len(a)
    A = np.zeros(n + 3)
    B = np.zeros(n + 3)
    C = np.zeros(n + 3)
    A[1 : n + 1] = a
    B[1:n] = b
    C[1:n] = c
    return n, A, B, C


def _factor(n, A, B, C, check=True):
    """J = L+ D+ U+ (increasing rows) and J = U- D- L- (decreasing rows).
    Returns None when the norm is infinite (exactly singular J)."""
    Dp = np.zeros(n + 3)
    Dm = np.zeros(n + 3)
    Lp = np.zeros(n + 3)
    Um = np.zeros(n + 3)

    Dp[1] = A[1]
    for i in range(1, n):
        if check and Dp[i] == 0 and B[i] * C[i] == 0:
            return None
        Lp[i] = B[i] / Dp[i]
        Dp[i + 1] = A[i + 1] - C[i] * Lp[i]

    Dm[n] = A[n]
    for i in range(n - 1, 0, -1):
        if check and Dm[i + 1] == 0 and B[i] * C[i] == 0:
            return None
        Um[i] = C[i] / Dm[i + 1]
        Dm[i] = A[i] - B[i] * Um[i]

    return Dp, Dm, Lp, Um


def nrminv(a, b, c):
    """Algorithm Nrminv (Fig. 4): ||J^-1||_1, assuming all factorizations exist."""
    n, A, B, C = _setup(a, b, c)
    with np.errstate(all="ignore"):
        Dp, Dm, Lp, Um = _factor(n, A, B, C, check=False)
        delta = np.zeros(n + 3)
        su = np.zeros(n + 3)
        sl = np.zeros(n + 3)

        delta[1] = 1.0 / Dm[1]
        for i in range(1, n):
            delta[i + 1] = delta[i] * Dp[i] / Dm[i + 1]  # eq. (4.11)

        for i in range(1, n):
            su[i + 1] = (su[i] + abs(delta[i])) * abs(Um[i])  # eq. (4.12)

        for i in range(n, 1, -1):
            sl[i - 1] = (sl[i] + abs(delta[i])) * abs(Lp[i - 1])  # eq. (4.13)

        return max(su[i] + sl[i] + abs(delta[i]) for i in range(1, n + 1))


def nrminv_final1(a, b, c):
    """Algorithm Nrminv Final1 (Fig. 7): NaN-free, handles zero / infinite pivots."""
    INF = np.inf
    n, A, B, C = _setup(a, b, c)
    with np.errstate(all="ignore"):
        f = _factor(n, A, B, C)
        if f is None:
            return INF
        Dp, Dm, Lp, Um = f

        if Dp[n] == 0 or Dm[1] == 0:
            return INF
        for i in range(2, n):
            if Dp[i - 1] == 0 and Dm[i + 1] == 0:
                return INF

        delta = np.zeros(n + 3)
        su = np.zeros(n + 3)
        sl = np.zeros(n + 3)

        delta[1] = 1.0 / Dm[1]
        for i in range(1, n):
            if Dp[i] == 0 or 1.0 / Dm[i + 1] == 0:  # pivot zero / infinite
                delta[i + 1] = 0.0
            elif Dm[i + 1] == 0:  # eq. (6.2)
                delta[i + 1] = -Dp[i] / (B[i] * C[i])
            elif 1.0 / Dp[i] == 0:  # eq. (6.1)
                delta[i + 1] = 1.0 / Dm[i + 1]
            elif delta[i] == 0:  # eq. (8.1), underflow
                delta[i + 1] = 1.0 / (Dm[i + 1] - B[i] * C[i] / Dp[i])
            else:  # eq. (4.11)
                delta[i + 1] = delta[i] / Dm[i + 1] * Dp[i]

            if 1.0 / delta[i + 1] == 0:
                return INF

        for i in range(1, n):  # upper column sums
            if su[i] + abs(delta[i]) == 0:  # eq. (6.3)
                su[i + 1] = (su[i - 1] + abs(delta[i - 1])) * abs(C[i - 1] / B[i]) + abs(1.0 / B[i])
            else:  # eq. (4.12)
                su[i + 1] = (su[i] + abs(delta[i])) * abs(Um[i])
            if 1.0 / su[i + 1] == 0:
                return INF

        for i in range(n, 1, -1):  # lower column sums
            if sl[i] + abs(delta[i]) == 0:  # eq. (6.4)
                sl[i - 1] = (sl[i + 1] + abs(delta[i + 1])) * abs(B[i] / C[i - 1]) + abs(1.0 / C[i - 1])
            else:  # eq. (4.13)
                sl[i - 1] = (sl[i] + abs(delta[i])) * abs(Lp[i - 1])
            if 1.0 / sl[i - 1] == 0:
                return INF

        gamma = 0.0
        for i in range(1, n + 1):
            val = su[i] + sl[i] + abs(delta[i])
            if val > gamma:
                gamma = val
        return gamma


def nrminv_final2(a, b, c):
    """Algorithm Nrminv Final2 (Fig. 8): 2x2 block pivoting, no division by tiny pivots."""
    INF = np.inf
    n, A, B, C = _setup(a, b, c)
    with np.errstate(all="ignore"):
        f = _factor(n, A, B, C)
        if f is None:
            return INF
        Dp, Dm, Lp, Um = f

        if Dp[n] == 0 or Dm[1] == 0:
            return INF
        for i in range(2, n):
            if Dp[i - 1] == 0 and Dm[i + 1] == 0:
                return INF

        delta = np.zeros(n + 3)
        su = np.zeros(n + 3)
        sl = np.zeros(n + 3)

        delta[1] = 1.0 / Dm[1]
        for i in range(1, n):
            # eq. (5.6)
            delta[i + 1] = 1.0 / (Dm[i + 1] - B[i] * C[i] / Dp[i])
            if 1.0 / delta[i + 1] == 0:
                return INF

        for i in range(1, n):  # upper column sums
            DET = Dm[i + 1] * A[i] - B[i] * C[i]
            if 1.0 / Dm[i + 1] == 0 or abs(Dm[i + 1] * A[i]) >= abs(DET):
                su[i + 1] = (su[i] + abs(delta[i])) * abs(Um[i])  # ordinary formula
            else:
                # block pivot, eq. (8.5)
                su[i + 1] = (
                    (su[i - 1] + abs(delta[i - 1])) * abs(C[i - 1] * C[i] / DET)
                    + abs(C[i] / (Dm[i + 1] * Dp[i] - B[i] * C[i]))
                )
            if 1.0 / su[i + 1] == 0:
                return INF

        for i in range(n, 1, -1):  # lower column sums
            DET = Dp[i - 1] * A[i] - B[i - 1] * C[i - 1]
            if 1.0 / Dp[i - 1] == 0 or abs(Dp[i - 1] * A[i]) >= abs(DET):
                sl[i - 1] = (sl[i] + abs(delta[i])) * abs(Lp[i - 1])
            else:
                sl[i - 1] = (
                    (sl[i + 1] + abs(delta[i + 1])) * abs(B[i - 1] * B[i] / DET)
                    + abs(B[i - 1] / (Dp[i - 1] * Dm[i] - B[i - 1] * C[i - 1]))
                )
            if 1.0 / sl[i - 1] == 0:
                return INF

        gamma = 0.0
        for i in range(1, n + 1):
            val = su[i] + sl[i] + abs(delta[i])
            if val > gamma:
                gamma = val
        return gamma


if __name__ == "__main__":
    n = 300
    a = np.full(n, 64.0)
    b = np.ones(n - 1)
    c = np.ones(n - 1)  # Type 6 test matrix
    J = np.diag(a) + np.diag(b, -1) + np.diag(c, 1)
    norm_J = np.linalg.norm(J, 1)

    for fn in (nrminv, nrminv_final1, nrminv_final2):
        print(f"{fn.__name__}: {norm_J * fn(a, b, c):.6f}")  # Expected: ~1.064516
        