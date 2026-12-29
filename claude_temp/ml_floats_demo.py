"""Prints the values quoted in the ml_floats report, one section per argument."""
import struct
import sys

import torch


def bits32(v: float) -> str:
    """Sign | exponent | fraction bits of v rounded to float32."""
    b = format(struct.unpack(">I", struct.pack(">f", v))[0], "032b")
    return f"{b[0]} | {b[1:9]} | {b[9:]}"


def s1():
    """Float formula and rounding."""
    for v in [1.0, 0.75, 0.1, -6.5]:
        print(f"{v!r:>6}: {bits32(v)}  float32 value = {torch.tensor(v).item()!r}")
    f = torch.finfo(torch.float32)
    print("eps", f.eps, "max", f.max, "min normal", f.tiny, "min subnormal", 2.0**-149)
    one = torch.tensor(1.0)
    for k in [1, 3, 5]:
        print(f"1 + {k}*2^-24 ->", (one + k * 2.0**-24).item(), "= 1 +", ((one + k * 2.0**-24) - 1).item() / 2**-23, "ulp")
    print("2^24 + 1 ->", (torch.tensor(2.0**24) + 1).item())
    print("0.1 float32 rel err", abs(torch.tensor(0.1).item() - 0.1) / 0.1)
    print("2^-150 ->", torch.tensor(2.0**-150).item(), " 2^-149*1.5 ->", torch.tensor(1.5 * 2.0**-149).item())
    print("4e38 ->", torch.tensor(4e38).item())
    print("float64 eps", torch.finfo(torch.float64).eps)


def s2():
    """What rounding does to operations, and the stable functions."""
    f32 = lambda v: torch.tensor(v, dtype=torch.float32)
    print("1e8 + 1 (f32) ->", (f32(1e8) + 1).item())
    d = (f32(1.0) + 1e-7) - 1
    print("(1 + 1e-7) - 1 (f32) ->", d.item(), "rel err", abs(d.item() - 1e-7) / 1e-7)
    print("exp(89) f32 ->", torch.exp(f32(89.0)).item(), " exp(-104) f32 ->", torch.exp(f32(-104.0)).item())
    t = torch.tensor(1e-10, dtype=torch.float64)
    print("log(1+1e-10) ->", torch.log(1 + t).item(), " log1p ->", torch.log1p(t).item())
    print("exp(1e-10)-1 ->", (torch.exp(t) - 1).item(), " expm1 ->", torch.expm1(t).item())
    z = f32(-200.0)
    print("log(sigmoid(-200)) f32 ->", torch.log(torch.sigmoid(z)).item(), " logsigmoid ->", torch.nn.functional.logsigmoid(z).item())
    v = f32([1000.0, 1000.0])
    print("log(sum(exp([1000,1000]))) ->", torch.log(torch.exp(v).sum()).item(), " logsumexp ->", torch.logsumexp(v, 0).item())


def s3():
    """ml-001: Gaussian bin mass, float32 vs float64."""
    sys.path.insert(0, "learning/problems/ml-001")
    from reference import codelength_bits
    x = torch.tensor([[[[0, 128, 255]]]], dtype=torch.uint8)
    print("example ->", codelength_bits(x, torch.tensor([[[[0.0, 128.0, 255.0]]]]), torch.ones(1, 1, 1, 3)).item())
    for dt in [torch.float32, torch.float64]:
        n = torch.distributions.Normal(torch.tensor(0.0, dtype=dt), torch.tensor(1.0, dtype=dt))
        hi, lo = n.cdf(torch.tensor(5.5, dtype=dt)), n.cdf(torch.tensor(4.5, dtype=dt))
        print(dt, "cdf(5.5) =", hi.item(), "cdf(4.5) =", lo.item(), "P =", (hi - lo).item(), "bits =", -torch.log2(hi - lo).item())


def s4():
    """ml-002: logistic bin mass in the far tail."""
    import torch.nn.functional as F
    sys.path.insert(0, "learning/problems/ml-002")
    from reference import codelength_bits
    x = torch.tensor([[[[0, 128, 255]]]], dtype=torch.uint8)
    print("example 1 ->", codelength_bits(x, torch.tensor([[[[0.0, 128.0, 255.0]]]]), torch.ones(1, 1, 1, 3)).item())
    a, b = torch.tensor(19950.0, dtype=torch.float64), torch.tensor(20050.0, dtype=torch.float64)
    print("sigmoid(b) - sigmoid(a) ->", (torch.sigmoid(b) - torch.sigmoid(a)).item())
    print("logsigmoid(b) =", F.logsigmoid(b).item(), " logsigmoid(-a) =", F.logsigmoid(-a).item(), " log(-expm1(a-b)) =", torch.log(-torch.expm1(a - b)).item())
    print("example 2 ->", codelength_bits(torch.tensor([[[[200]]]], dtype=torch.uint8), torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), 0.01)).item())
    a, b = torch.tensor(0.3, dtype=torch.float64), torch.tensor(1.3, dtype=torch.float64)
    print("identity check at a=0.3,b=1.3:", (torch.sigmoid(b) - torch.sigmoid(a)).item(), (torch.sigmoid(b) * torch.sigmoid(-a) * (1 - torch.exp(a - b))).item())


def s5():
    """ml-003: mixtures in log space."""
    sys.path.insert(0, "learning/problems/ml-003")
    from reference import codelength_bits
    x = torch.tensor([[[[0, 128, 255]]]], dtype=torch.uint8)
    mean = torch.tensor([[0.0, 128.0, 255.0], [50.0, 50.0, 50.0]]).view(1, 2, 1, 1, 3)
    scale = torch.tensor([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]]).view(1, 2, 1, 1, 3)
    print("example ->", codelength_bits(x, torch.zeros(1, 2, 1, 1, 3), mean, scale).item())
    lg = torch.tensor([800.0, 0.0])
    print("softmax via exp/sum f32 ->", (torch.exp(lg) / torch.exp(lg).sum()).tolist(), " log_softmax ->", torch.log_softmax(lg, 0).tolist())
    lp = torch.tensor([-20000.0, -30000.0], dtype=torch.float64) + torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64))
    print("log(sum(exp(lp))) ->", torch.log(torch.exp(lp).sum()).item(), " logsumexp ->", torch.logsumexp(lp, 0).item())


def s6():
    """ml-004: merging log-sum-exp partials across chunks."""
    import math
    sys.path.insert(0, "learning/problems/ml-004")
    from reference import readout
    q = torch.ones(3, 1, dtype=torch.float64)
    k = torch.tensor([[0.0], [math.log(3)]], dtype=torch.float64)
    v = torch.tensor([[0.0], [4.0]], dtype=torch.float64)
    out, lse = readout(q, k, v, 1.0, torch.tensor([2, 1, 0]), chunk=1)
    print("example 1, chunk=1 -> out", out.flatten().tolist(), "lse", lse.tolist())
    s = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0], dtype=torch.float64)
    m1, z1 = s[:2].max(), torch.exp(s[:2] - s[:2].max()).sum()
    m2, z2 = s[2:].max(), torch.exp(s[2:] - s[2:].max()).sum()
    m = max(m1, m2)
    print("chunk A: m1", m1.item(), "z1", z1.item(), " chunk B: m2", m2.item(), "z2", z2.item())
    print("merged lse", (m + torch.log(z1 * torch.exp(m1 - m) + z2 * torch.exp(m2 - m))).item(), " direct", torch.logsumexp(s, 0).item())
    print("exp(30000.) f64 ->", torch.exp(torch.tensor(30000.0, dtype=torch.float64)).item())
    ninf = torch.tensor(-math.inf, dtype=torch.float64)
    print("exp(-inf - (-inf)) ->", torch.exp(ninf - ninf).item(), " exp(-inf - 0) ->", torch.exp(ninf - 0).item())
    print("full score matrix bytes [512, 65536] f64 =", 512 * 65536 * 8 / 2**20, "MiB;  one chunk [512, 2048] =", 512 * 2048 * 8 / 2**20, "MiB")


if __name__ == "__main__":
    globals()["s" + sys.argv[1]]()
