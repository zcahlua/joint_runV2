"""A deterministic set of weights for the project's unmodified v1 Executor.

Only the original structural inputs are used. This is an existence witness for the
base graph family, not a trained model. Importing this module does not require Torch.
"""
import math
from dataclasses import dataclass


WIDTH, HIDDEN, MSG = 64, 128, 16
FEATURES = WIDTH + 3 + 9 * 3 * MSG + 2
BITS = "high special candidate L2 L3 L4 L5 M2 big mixed E1 E2 mark decided".split()
ROUTING_BITS = "preview fresh paid last_gate".split()
BASE = 3
ACTIVE = BASE + 2 * len(BITS)


def fields(with_router=False):
    return BITS + (ROUTING_BITS if with_router else [])


@dataclass
class Form:
    """An affine form in the inputs of one linear layer."""
    terms: dict
    bias: float = 0.

    def __add__(self, other):
        other = form(other)
        out = self.terms.copy()
        for j, coeff in other.terms.items():
            out[j] = out.get(j, 0.) + coeff
        return Form({j: x for j, x in out.items() if x}, self.bias + other.bias)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, a):
        if not isinstance(a, (int, float)):
            raise TypeError("An affine form can only be multiplied by a scalar.")
        return Form({j: a * x for j, x in self.terms.items()}, self.bias * a)

    __rmul__ = __mul__

    def key(self):
        return self.bias, tuple(sorted(self.terms.items()))


def form(x):
    return x if isinstance(x, Form) else Form({}, float(x))


def unit(j):
    return Form({j: 1.})


def decode(offset=0):
    # Initialization has a single distance coordinate and no signed bit pairs.
    phase = sum(unit(offset + j) for j in range(BASE))
    return {bit: .5 * (unit(offset + BASE + 2 * j) + 1 - phase)
            for j, bit in enumerate(BITS)}


class Circuit:
    """Two linear layers with exactly one intervening ReLU."""
    def __init__(self, din, dout):
        self.din, self.dout = din, dout
        self.hinges = []
        self.cache = {}
        self.output = [form(0) for _ in range(dout)]

    def hinge(self, x):
        x = form(x)
        key = x.key()
        if key not in self.cache:
            if len(self.hinges) >= HIDDEN:
                raise ArithmeticError("Hidden width exceeded.")
            self.cache[key] = len(self.hinges)
            self.hinges.append(x)
        return unit(self.cache[key])

    def ge(self, x, cutoff=1):
        # Full plateaus on radius-1/4 boxes around integer arguments.
        a = 4 * (x - cutoff)
        return .5 * (self.hinge(a + 3) - self.hinge(a + 1))

    def eq(self, x, target=0):
        return self.ge(x, target) - self.ge(x, target + 1)

    def write(self, i, x):
        self.output[i] = form(x)

    def load_(self, network):
        """Fill the two existing Linear modules. Called under torch.no_grad()."""
        for layer, rows, shape in ((network[0], self.hinges, (HIDDEN, self.din)),
                                   (network[2], self.output, (self.dout, HIDDEN))):
            if tuple(layer.weight.shape) != shape:
                raise ValueError((tuple(layer.weight.shape), shape))
            layer.weight.zero_()
            layer.bias.zero_()
            for k, row in enumerate(rows):
                layer.bias[k] = row.bias
                for j, x in row.terms.items():
                    layer.weight[k, j] = x


def marginal():
    g = Circuit(WIDTH, MSG)
    b = decode()
    g.write(0, 1)
    for j, key in enumerate(("high", "L2", "L3", "M2", "mark"), 1):
        g.write(j, g.ge(b[key]))
    return g


def joint():
    g = Circuit(2 * WIDTH, MSG)
    a, b = decode(), decode(WIDTH)

    def paired(left, right):
        return g.ge(a[left] + b[right], 2)

    g.write(0, paired("L4", "L4") + paired("L5", "L5") -
            paired("L4", "L5") - paired("L5", "L4"))
    g.write(1, paired("mark", "L5") + paired("L5", "mark"))
    g.write(2, paired("mark", "M2") + paired("M2", "mark"))
    g.write(3, g.ge(a["M2"]) + g.ge(b["M2"]) - 2 * paired("M2", "M2"))
    return g


def broadcast():
    g = Circuit(WIDTH, 1)
    b = decode()
    g.write(0, math.atanh(.5) * (g.ge(b["special"]) + g.ge(b["mixed"] + b["mark"], 2)))
    return g


def head():
    g = Circuit(WIDTH, 1)
    b = decode()
    g.write(0, g.ge(b["decided"]) - 2 * g.ge(b["mark"]))
    return g


def update(with_router=False, memory="hold"):
    g = Circuit(FEATURES, WIDTH)
    old = decode()
    h0, h1, h2 = (unit(WIDTH + i) for i in range(3))
    public, paid = 2 * unit(FEATURES - 2), unit(FEATURES - 1)

    def field(i, j, side, k=0):
        return unit(WIDTH + 3 + (3 * (3 * i + j) + side) * MSG + k)

    c, z = field(1, 1, 0), field(2, 2, 0)
    mixed = field(1, 2, 0) + field(2, 1, 0)
    b = {}
    b["high"] = g.ge(c - 8 * (1 - h0), 4)
    b["special"] = g.eq(64 * (8 * (1 - h0) + c - 4) + z, 8)
    b["candidate"] = g.ge(1 - c - 8 * (1 - h2), 0)
    sz = z - 64 * (2 * (1 - h2) + c - 1)
    for j in (2, 3, 4, 5):
        b["L" + str(j)] = g.eq(sz - 64 * mixed, j)
    b["M2"] = g.eq(sz, 2) - b["L2"]
    b["big"] = g.ge(sz, 4) - b["L4"] - b["L5"]
    b["mixed"] = g.ge(mixed - 16 * (1 - h2))
    b["E1"] = g.eq(z - 64 * (1 - h1), 1)
    b["E2"] = g.eq(z - 64 * (1 - h1), 2)

    left_high, right_high = field(0, 2, 0, 1), field(2, 0, 1, 1)
    l2, r2 = field(2, 2, 0, 2), field(2, 2, 1, 2)
    l3 = field(2, 2, 0, 3) + field(2, 2, 1, 3)
    m2 = field(2, 2, 0, 4) + field(2, 2, 1, 4)
    nl, nr = field(2, 2, 0, 5), field(2, 2, 1, 5)
    n = nl + nr
    score, j5, jm, xor = (field(2, 2, 2, j) for j in range(4))

    # The tests are disjoint on the invariant code domain.
    v = 3 - old["candidate"] - left_high - right_high + old["mark"]
    elig = old["big"] + l2 + r2
    new = form(0)
    for i in (1, 2):
        new += g.eq(128 * (v + n) + 32 * (elig - i) + 2 * l3 - score - 2)
        new += g.eq(16 * v + 8 * (n - 1) + 2 * (elig - i) + j5 - 1)
    new += g.eq(128 * (v + nr) + 64 * (nl - 1) + r2 - 1)
    new += g.eq(128 * (v + nl) + 64 * (nr - 1) + l2 - 1)

    u1 = 1 - old["E1"] + old["decided"] + 1 - public
    u2 = 1 - old["E2"] + old["decided"] + 1 - paid
    first = g.ge(1 - u1) if with_router else g.eq(u1)
    decide = first + g.eq(2 * u2 + n - 1) + g.eq(4 * (u2 + n) + m2 - 2)
    neg = (g.eq(2 * u1 + n + m2 - 1) + g.eq(4 * u2 + 2 * (n - 1) + jm)
           + g.eq(4 * (u2 + n) + xor - 2))
    b["decided"] = g.ge(old["decided"]) + decide
    if memory == "hold":
        retain = g.ge(old["mark"])
    elif memory in ("erase", "toggle"):
        # Retain distance-two marks, independent of what an edge stores.
        retain = g.ge(old["mark"] + old["candidate"], 2)
        if memory == "toggle":
            retain += g.ge(old["decided"] + 1 - old["mark"], 2)
    else:
        raise ValueError("Expected hold, erase or toggle.")
    b["mark"] = retain + new + neg

    if with_router:
        b["preview"] = g.eq(64 * (8 * (1 - h0) + c - 2) + z, 3)
        b["fresh"] = new
        b["paid"] = g.hinge(paid)
        b["last_gate"] = g.ge(mixed - 16 * (1 - h2), 3)

    # A signed pair for each bit has mean zero and constant squared norm.
    # Cancel the residual on active coordinates and all three initial tags.
    code = [form(0) for _ in range(BASE)]
    for key in fields(with_router):
        code.extend([2 * b[key] - 1, 1 - 2 * b[key]])
    for j, value in enumerate(code):
        g.write(j, value + 2 - g.hinge(unit(j) + 2))
    return g


def online():
    """Consume only state bits and the bounded t==2 flag in the existing Online class."""
    g = Circuit(WIDTH + 5, 1)
    b = {bit: .5 * (1 + unit(BASE + 2 * j)) for j, bit in enumerate(fields(True))}
    second = unit(WIDTH + 2)
    preview = g.ge(second + b["preview"], 2)
    base = 1 - second + b["fresh"]
    q = (g.ge(base + b["last_gate"], 3)
         + g.ge(base + 1 - b["mixed"] + b["big"], 4)
         + g.ge(base + b["L5"] + 1 - b["paid"], 4))
    g.write(0, 2 * (preview + q) - 1)
    return g


def circuits(with_router=False, memory="hold"):
    if with_router and memory == "toggle":
        raise ValueError("The 117-unit toggle example uses prescribed actions.")
    return dict(left=marginal(), right=marginal(), joint=joint(),
                global_score=broadcast(), update=update(with_router, memory), head=head())


def fill_witness_(executor, policy=None, *, memory="hold"):
    """For a NEW scratch Executor only. This replaces all its weights in memory."""
    import torch
    with_router = policy is not None
    nets = circuits(with_router, memory)
    count = len(fields(with_router))
    if executor.h != WIDTH or executor.m != MSG:
        raise ValueError("Use the released dimensions 64, 128, 16.")
    with torch.no_grad():
        for key, net in nets.items():
            net.load_(getattr(executor, key))
        executor.norm.weight.zero_()
        executor.norm.weight[BASE:BASE + 2 * count] = math.sqrt(2 * count / WIDTH + executor.norm.eps)
        executor.norm.bias.zero_()
        if with_router:
            nets["online"] = online()
            nets["online"].load_(policy.local)
    return {key: len(circuit.hinges) for key, circuit in nets.items()}


if __name__ == "__main__":
    for router in (False, True):
        nets = circuits(router)
        if router:
            nets["online"] = online()
        print({key: len(circuit.hinges) for key, circuit in nets.items()})
