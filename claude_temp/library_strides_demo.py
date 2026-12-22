"""Demo outputs for learning/.reports/library_strides. Run: python claude_temp/library_strides_demo.py <section>"""
import sys

import torch


def s1():
    """Section 1: storage, offset, sizes, strides."""
    x = torch.arange(16).view(1, 1, 4, 4)
    print("x =", x, sep="\n")
    print("storage length:", x.untyped_storage().nbytes() // x.element_size(), "elements")
    print("flat storage :", x.flatten().tolist())
    print("offset       :", x.storage_offset())
    print("size         :", tuple(x.shape))
    print("stride       :", x.stride())
    b, c, i, j = 0, 0, 2, 3
    addr = x.storage_offset() + b * x.stride(0) + c * x.stride(1) + i * x.stride(2) + j * x.stride(3)
    print(f"address of x[{b},{c},{i},{j}] = {x.storage_offset()} + {b}*{x.stride(0)} + {c}*{x.stride(1)} + {i}*{x.stride(2)} + {j}*{x.stride(3)} = {addr}")
    print("storage[addr] =", x.flatten()[addr].item(), " x[0,0,2,3] =", x[0, 0, 2, 3].item())
    y = torch.zeros(2, 3, 4, 5)
    print("contiguous [2,3,4,5] stride:", y.stride())


def ptr(t):
    return t.untyped_storage().data_ptr()


def info(name, t):
    print(f"{name}: size={tuple(t.shape)} stride={t.stride()} offset={t.storage_offset()} contiguous={t.is_contiguous()}")


def s2():
    """Section 2: views vs copies."""
    x = torch.arange(16).view(1, 1, 4, 4)
    info("x", x)
    y = x[:, :, 1:3, 1:3]
    info("y = x[:, :, 1:3, 1:3]", y)
    print("y =", y.tolist(), " shares storage:", ptr(y) == ptr(x))
    print("y[0,0,1,1] addr = 5 + 1*4 + 1*1 =", 5 + 4 + 1, " value:", y[0, 0, 1, 1].item())
    t = x.transpose(2, 3)
    info("t = x.transpose(2, 3)", t)
    print("t shares storage:", ptr(t) == ptr(x))
    try:
        t.view(16)
    except RuntimeError as e:
        print("t.view(16) -> RuntimeError:", str(e).split(".")[0])
    r = t.reshape(16)
    print("t.reshape(16) =", r.tolist(), " shares storage:", ptr(r) == ptr(x))
    v = x.view(1, 1, 2, 2, 2, 2)
    info("x.view(1, 1, 2, 2, 2, 2)", v)
    print("shares storage:", ptr(v) == ptr(x))


def s3():
    """Section 3: library-001 patchify."""
    x = torch.arange(16).view(1, 1, 4, 4)
    B, C, H, W, p = 1, 1, 4, 4, 2
    v = x.view(B, C, H // p, p, W // p, p)
    info("v = x.view(B, C, nH, p, nW, p)", v)
    q = v.permute(0, 2, 4, 1, 3, 5)
    info("q = v.permute(0, 2, 4, 1, 3, 5)", q)
    print("q shares storage with x:", ptr(q) == ptr(x))
    out = q.reshape(-1, C, p, p)
    info("out = q.reshape(-1, C, p, p)", out)
    print("out shares storage with x:", ptr(out) == ptr(x))
    for k in range(4):
        print(f"out[{k}] =", out[k, 0].tolist())
    print("q[0,1,0,0] (patch i=1, j=0) =", q[0, 1, 0, 0].tolist())
    r = torch.func.rearrange(x, "b c (h p1) (w p2) -> (b h w) c p1 p2", p1=p, p2=p)
    print("rearrange equal:", torch.equal(r, out))


def s4():
    """Section 4: library-002 sliding patches."""
    x = torch.arange(16).view(1, 1, 4, 4)
    p, s = 3, 1
    nH = nW = (4 - p) // s + 1
    sB, sC, sH, sW = x.stride()
    a = x.as_strided((1, 1, nH, nW, p, p), (sB, sC, s * sH, s * sW, sH, sW), x.storage_offset())
    info("as_strided", a)
    u = x.unfold(2, p, s)
    info("x.unfold(2, p, s)", u)
    u = u.unfold(3, p, s)
    info("x.unfold(2, p, s).unfold(3, p, s)", u)
    print("equal:", torch.equal(a, u), " shares storage:", ptr(a) == ptr(x), ptr(u) == ptr(x))
    print("patch (0,1) =", u[0, 0, 0, 1].tolist())
    print("patch (1,0) =", u[0, 0, 1, 0].tolist())
    big = torch.arange(25).view(1, 1, 5, 5)
    xs = big[:, :, 1:, 1:]
    info("xs = big[:, :, 1:, 1:]", xs)
    print("xs =", xs[0, 0].tolist())
    p, s = 3, 1
    wrong = xs.as_strided((1, 1, 2, 2, p, p), (16, 16, 4, 1, 4, 1), 0)
    sB, sC, sH, sW = xs.stride()
    right = xs.as_strided((1, 1, 2, 2, p, p), (sB, sC, s * sH, s * sW, sH, sW), xs.storage_offset())
    print("contiguous-assumption patch (0,0) =", wrong[0, 0, 0, 0].tolist())
    print("from xs.stride()      patch (0,0) =", right[0, 0, 0, 0].tolist())
    print("unfold                patch (0,0) =", xs.unfold(2, p, s).unfold(3, p, s)[0, 0, 0, 0].tolist())


def s5():
    """Section 5: library-003 overlap-average unpatchify."""
    import time
    import torch.nn.functional as F
    x = torch.arange(16.).view(1, 1, 4, 4)
    p, s, H, W = 3, 1, 4, 4
    pt = x.unfold(2, p, s).unfold(3, p, s).clone()
    pt[0, 0, 0, 0] += 4.0
    B, C, nH, nW = pt.shape[:4]
    cols = pt.permute(0, 1, 4, 5, 2, 3).reshape(B, C * p * p, nH * nW)
    print("cols shape:", tuple(cols.shape))
    print("cols[0, :, 0] (patch 0 flattened) =", cols[0, :, 0].tolist())
    total = F.fold(cols, (H, W), kernel_size=p, stride=s)
    count = F.fold(torch.ones(1, p * p, nH * nW), (H, W), kernel_size=p, stride=s)
    print("total =", total[0, 0].tolist())
    print("count =", count[0, 0].tolist())
    print("mean  =", (total / count.clamp(min=1))[0, 0].tolist())
    bad = pt.reshape(B, C * p * p, nH * nW)
    print("without permute, mean =", (F.fold(bad, (H, W), kernel_size=p, stride=s) / count)[0, 0].tolist())
    img = torch.zeros(B, C, H, W)
    cnt = torch.zeros(H, W)
    for u in range(p):
        for v in range(p):
            img[:, :, u:u + s * nH:s, v:v + s * nW:s] += pt[:, :, :, :, u, v]
            cnt[u:u + s * nH:s, v:v + s * nW:s] += 1
    print("offset-loop mean equal to fold:", torch.equal(img / cnt.clamp(min=1), total / count.clamp(min=1)))
    torch.manual_seed(0)
    big = torch.randn(1, 3, 256, 256).unfold(2, 8, 1).unfold(3, 8, 1)
    B, C, nH, nW, p, _ = big.shape
    t0 = time.perf_counter()
    tot = torch.zeros(B, C, 256, 256)
    for i in range(nH):
        for j in range(nW):
            tot[:, :, i:i + p, j:j + p] += big[:, :, i, j]
    t1 = time.perf_counter()
    tot2 = torch.zeros(B, C, 256, 256)
    for u in range(p):
        for v in range(p):
            tot2[:, :, u:u + nH, v:v + nW] += big[:, :, :, :, u, v]
    t2 = time.perf_counter()
    tot3 = F.fold(big.permute(0, 1, 4, 5, 2, 3).reshape(B, C * p * p, nH * nW), (256, 256), kernel_size=p, stride=1)
    t3 = time.perf_counter()
    print(f"[1,3,256,256], p=8, s=1, {nH*nW} positions: position loop {t1-t0:.3f} s, offset loop {t2-t1:.3f} s, fold {t3-t2:.3f} s")
    print("all three sums agree:", torch.allclose(tot, tot2, atol=1e-4), torch.allclose(tot, tot3, atol=1e-4))


if __name__ == "__main__":
    {"1": s1, "2": s2, "3": s3, "4": s4, "5": s5}[sys.argv[1]]()
