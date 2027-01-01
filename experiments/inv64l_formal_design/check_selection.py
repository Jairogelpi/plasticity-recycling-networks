"""Finite logic checks only. No model is trained and no random benchmark is run."""
from itertools import product


def enumerate_menus():
    checked = 0
    for n in (2, 3, 4):
        rows = list(product(range(n), repeat=3))
        for menu in product(range(2**n), repeat=2):
            for q in range(n):
                accidents = 0
                for row in rows:
                    picked = next((m for m in menu if all(m & (1 << x) for x in row)), None)
                    accidents += picked is not None and picked.bit_count() <= q
                    checked += 1
                assert accidents <= 2*q**3
    return checked


def acquire(bank, label):
    calls = 0

    def ask(x):
        nonlocal calls
        calls += 1
        return label(x)

    last = ask(1023)
    candidates = [i for i, b in enumerate(bank) if abs(b + 5 - last) <= 2]
    if len(candidates) != 1:
        return None, calls
    i, = candidates
    lo, hi = 0, 1023
    while lo < hi:
        mid = (lo + hi) // 2
        if ask(mid) - bank[i] >= 3:
            hi = mid
        else:
            lo = mid + 1
    return (i, lo), calls


def controls():
    bank = list(range(0, 80, 10))
    for (i, b), j, sign in product(enumerate(bank), range(1024), (-1, 1)):
        def label(x):
            return b + 5*(x >= j) + sign*(2 if x % 2 == 0 else -2)
        assert acquire(bank, label) == ((i, j), 11)
    assert acquire([60, 59], lambda x: 63) == (None, 1)
    assert acquire([60, 61], lambda x: 63)[0] is not None
    assert acquire(bank, lambda x: 1000) == (None, 1)
    for k, t in ((8, 173), (1, 133)):
        assert 1000*k*972**t <= 1024**t
        assert 1000*k*972**(t-1) > 1024**(t-1)
    # An entire repeated holdout can miss every error elsewhere.
    predicts = lambda x: 60 + 5*(x >= 731)
    observed = lambda x: 62 if x == 0 else 1000
    assert all(abs(predicts(x)-observed(x)) <= 2 for x in [0]*173)
    assert sum(abs(predicts(x)-observed(x)) > 2 for x in range(1024)) == 1023


if __name__ == "__main__":
    controls()
    print("PASS:", enumerate_menus(), "menu/row/cutoff combinations,",
          "16384 anchor searches, ambiguity, no match, budget boundaries and blind spot")
