"""Search for the smallest input where the user's shrink-the-costlier-end greedy (break bug fixed) is wrong."""
import itertools


def greedy(S, a):
    p = [0]
    for x in a:
        p.append(p[-1] + x)
    l, r = 0, len(a)
    while l < r:
        if p[r] - p[l] > S:
            if p[r] - p[r - 1] > p[l + 1] - p[l]:
                r -= 1
            else:
                l += 1
        else:
            return r - l
    return 0


def brute(S, a):
    return max([r - l for l in range(len(a)) for r in range(l + 1, len(a) + 1) if sum(a[l:r]) <= S] + [0])


for n in range(1, 7):
    for a in itertools.product(range(4), repeat=n):
        for S in range(6):
            if greedy(S, list(a)) != brute(S, list(a)):
                print("S =", S, "a =", list(a), "greedy", greedy(S, list(a)), "correct", brute(S, list(a)))
                raise SystemExit
