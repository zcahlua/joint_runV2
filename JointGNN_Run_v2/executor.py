"""P5 B2. Independent, single-depth, supplied-word fits on the training graphs.

The guarded launcher owns device admission, run identity and locking.  This file
has no import-time dependency on PyTorch and never imports the old fit scripts.
"""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from statistics import fmean


VARIANTS = ("Base", "T", "Q", "T+Q")
GOALS = ("true", "half")
EPS = 1e-5
CHECK_TOL = 1e-9
METRICS = ("robust_order", "robust_reverse", "accuracy", "accuracy_all_four",
           "robust_classification", "mean_margin", "mean_abs_margin",
           "mean_abs_offset", "min_pair_gap", "shared_threshold_gap", "centered_accuracy",
           "ordered_raw_fail", "bce")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _snapshots(stage, steps):
    _require(type(steps) is int, "optimizer step count must be an integer")
    if stage == "smoke" and steps == 2:
        return [0, 2]
    if stage == "train" and steps in (93, 500, 1000):
        return [s for s in (0, 93, 500, 1000) if s <= steps]
    raise ValueError("executor requires smoke=2 or train=93/500/1000 updates per arm")


def _core_scores(labels, raw):
    """A zero raw logit predicts 1. No graph-dependent recentering at inference."""
    _require(len(raw) == 4 and sorted(labels) == [0, 0, 1, 1] and
             all(map(math.isfinite, raw)), "expected four finite logits, two per class")
    pos, neg = ([z for z, y in zip(raw, labels) if y == c] for c in (1, 0))
    gap, rev = min(pos) - max(neg), min(neg) - max(pos)
    signed = min(min(pos), -max(neg))
    correct = sum((z >= 0) == bool(y) for z, y in zip(raw, labels))
    offset = fmean(raw)
    centered = sum((z >= offset) == bool(y) for z, y in zip(raw, labels))
    losses = [max(t, 0.) + math.log1p(math.exp(-abs(t)))
              for t in (z if not y else -z for z, y in zip(raw, labels))]
    return dict(labels="".join(map(str, labels)), **{f"z{i}": z for i, z in enumerate(raw)},
                correct=correct, accuracy=correct / 4, accuracy_all_four=int(correct == 4),
                min_pair_gap=gap, reverse_gap=rev, min_signed_logit=signed,
                robust_order=int(gap > EPS), robust_reverse=int(rev > EPS),
                robust_classification=int(signed > EPS), mean_logit=offset,
                smallest_positive=min(pos), largest_negative=max(neg),
                centered_accuracy=centered/4, ordered_raw_fail=int(gap > EPS and signed <= EPS),
                margin=fmean(pos) - fmean(neg), bce=fmean(losses),
                within_label_linf=max(max(v) - min(v) for v in (pos, neg)))


def _u22_index(x):
    """Topology-only U22 layout from round 16. Padding 0 never aliases a state."""
    import torch
    width = max(w for part in x.parts for w in part.chunks)
    dst, left, right, counts = [], [], [], []
    for off, part in zip(x.offsets, x.parts):
        counts.append(0)
        for w, (slots, rows) in part.chunks.items():
            use = slots % 9 == 8
            if not use.any().item():
                continue
            dst.append(slots[use] // 9 + off)
            rr = rows[use]
            counts[-1] += int((rr > 0).sum())
            pos = (rr - 1).clamp_min(0)
            for ids, out in ((part.left, left), (part.right, right)):
                raw = ids.index_select(0, pos.flatten()).reshape_as(pos)
                native = torch.where(rr != 0, raw + off + 1, 0)
                out.append(torch.nn.functional.pad(native, (0, width - w)))
    _require(dst and all(counts), "missing U22 channel in synthetic cohort")
    d, l, r = [torch.cat(v).to(x.device) for v in (dst, left, right)]
    return d, l, r, x.owner.index_select(0, d), counts


def _residual(h, x, index, chosen, variant):
    import torch
    dest, left, right, owners, _ = index
    used = h.new_tensor([i in chosen for i in x.all], dtype=torch.bool).index_select(0, owners)
    padded = torch.cat([h.new_zeros((1, h.shape[1])), h], 0)
    extra = torch.zeros_like(h)

    def gather(ids, ix):
        a = ids.index_select(0, ix)
        return padded.index_select(0, a.flatten()).reshape(*a.shape, -1)

    def total(v):
        return v.sort(dim=1).values.sum(dim=1)

    if "T" in variant and len(chosen) < x.size:
        ix = (~used).nonzero(as_tuple=True)[0]
        p = dest.index_select(0, ix)
        n = (left.index_select(0, ix) > 0).sum(1, keepdim=True).to(h.dtype)
        # Independent marginal reductions. No aligned product on the W branch.
        move = total(gather(left, ix)) + total(gather(right, ix)) - 2*n*h.index_select(0, p)
        extra = extra.index_copy(0, p, move)
    if "Q" in variant and chosen:
        ix = used.nonzero(as_tuple=True)[0]
        p = dest.index_select(0, ix)
        n = (left.index_select(0, ix) > 0).sum(1, keepdim=True).to(h.dtype)
        a, b = gather(left, ix), gather(right, ix)
        extra = extra.index_copy(0, p, total(a*b) - total(a)*total(b)/n)
    return extra


def make_executor(cfg, variant, device, dtype):
    """Same parameters and readout as v1. Only actual W/F actions after round 1 add skips."""
    _require(variant in VARIANTS, "unknown executor variant")
    import torch
    from jointgnn.neural import Executor

    class Ablation(Executor):
        def init(self, x):
            self.round = 0
            self.extra_work = {"T": 0, "Q": 0}
            if self.trace is not None:
                self.trace.clear()
            if variant != "Base" and x is not self.last_batch:
                self.index22 = _u22_index(x)
                self.last_batch = x
            return super().init(x)

        def step(self, h, x, chosen):
            self.round += 1
            capture = self.trace is not None
            if capture and torch.is_grad_enabled():
                raise RuntimeError("only capture forward diagnostics without gradients")
            adding = self.round >= 2 and (
                ("T" in variant and len(chosen) < x.size) or ("Q" in variant and bool(chosen)))
            extra = _residual(h, x, self.index22, chosen, variant) if adding else None
            before = []

            def pre_norm(_, args):
                before.append(args[0])
                if adding:
                    return (args[0] + extra,)

            hook = self.norm.register_forward_pre_hook(pre_norm) if adding or capture else None
            try:
                result, calls = super().step(h, x, chosen)
            finally:
                if hook is not None:
                    hook.remove()
            _require(len(before) == int(adding or capture), "LayerNorm hook count")
            if adding:
                for i, rows in enumerate(self.index22[-1]):
                    key = "Q" if i in chosen else "T"
                    if key in variant:
                        self.extra_work[key] += rows
            if capture:
                self.trace.append((h, before[0], extra, result, tuple(chosen)))
            return result, calls

    model = Ablation(cfg).to(device=device, dtype=dtype)
    model.variant = variant
    model.trace = model.last_batch = None
    return model


def _batch(items, device):
    import torch
    from jointgnn.batch import pack
    from jointgnn.plans import target
    x, y = pack(items, device)
    x.tag = x.tag.double()
    labels = y.label.double()
    words = [target(g.D, g.A) for g in items]
    _require(x.tag.dtype == labels.dtype == torch.float64 and
             all(w == "W"*(g.A[0]-1) + "F" + "W"*(g.D-g.A[0]) for g, w in zip(items, words)),
             "invalid dtype or physical F position")
    return x, y, labels, words


def _forward(model, batch, weak=False):
    from jointgnn.neural import rollout
    x, y, _, words = batch
    depth = len(words[0])
    plan = ["W"*depth]*x.size if weak else words
    run = rollout(model, None, x, "weak" if weak else "oracle", depth, 1, words=plan)
    _require(run.executed == run.requested == plan and run.blocked == ["0"*depth]*x.size,
             "incorrect supplied-word execution or blocked requests")
    return model.read(run.h, y), run


def _roles(item):
    """Diagnostic coordinates only, reconstructed after the rollout as in rounds 13 and 16."""
    from jointgnn.core import Pairs
    pos = [None, -2, 2]
    for j in range(2, item.D + 1):
        p = pos[j-1]
        pos.append(p + (1 if p > 0 else -1)*(4 if j in item.A else 2))
    lo = min(pos[1:])
    main = [None] + [(2*(p-lo), 2*(p-lo)+1) for p in pos[1:]]
    terminal = {tuple(sorted((main[-2][a], main[-1][b]))): int(a == b)
                for a in (0, 1) for b in (0, 1)}
    _require(terminal == dict(zip(item.queries, item.labels)), "misaligned role diagnostic")
    return main, Pairs([item.g]).index[0]


def _transport(trace, items, offsets, key):
    """Measure the added signal on both orientations and verify its local identity."""
    import torch
    _require(len(trace) == key["D"], "missing diagnostic rounds")
    rows = []
    roles = [_roles(item) for item in items]
    for t, (h, before, extra, result, chosen) in enumerate(trace, 1):
        old, base, post = [v.cpu() for v in (h, before, result)]
        skip = torch.zeros_like(old) if extra is None else extra.cpu()
        for i, ((main, idx), item, off) in enumerate(zip(roles, items, offsets)):
            paid = i in chosen
            _require(paid == (t == item.A[0]), "unexpected diagnostic action")
            for reverse in (False, True):
                a, b = main[t:t+2]
                if reverse:
                    a, b = b, a
                p, q = [idx[a[0], v] + off for v in b]
                observed = skip[p] - skip[q]
                expected = torch.zeros_like(observed)
                previous = None
                if t > 1:
                    c, d = main[t-1:t+1]
                    if not reverse:
                        c, d = d, c
                    prev = old[off+idx[c[0], d[0]]] - old[off+idx[c[0], d[1]]]
                    previous = prev.abs().max().item()
                    if not paid and "T" in key["variant"]:
                        expected = prev
                    if paid and "Q" in key["variant"]:
                        u, v = main[t-1]
                        da = old[off+idx[a[0], u]] - old[off+idx[a[0], v]]
                        db = old[off+idx[u, b[0]]] - old[off+idx[v, b[0]]]
                        expected = da*db
                error = (observed - expected).abs().max().item()
                _require(error <= CHECK_TOL, "U22 directional identity mismatch")
                rows.append(dict(**key, j=item.A[0], t=t, action="F" if paid else "W",
                                 orientation="rev" if reverse else "fwd", previous_linf=previous,
                                 old_target_linf=(old[p]-old[q]).abs().max().item(),
                                 base_linf=(base[p]-base[q]).abs().max().item(),
                                 extra_linf=observed.abs().max().item(), extra_error_linf=error,
                                 pre_norm_linf=((base[p]+skip[p])-(base[q]+skip[q])).abs().max().item(),
                                 post_norm_linf=(post[p]-post[q]).abs().max().item()))
    return rows


def _kernel_check(items, device):
    """Check masked residuals and their gradients independently on the first two training graphs."""
    import torch
    from jointgnn.core import Pairs
    x, _, _, _ = _batch(items[:2], device)
    index = _u22_index(x)
    vectors = [[float(i % 7 - 3), float(i % 11 - 5)] for i in range(x.P)]
    h = torch.tensor(vectors, dtype=torch.float64, device=device, requires_grad=True)
    local = [Pairs([item.g]) for item in items[:2]]
    worst = 0.
    for mask in ((), (0,), (1,), (0, 1)):
        for variant in VARIANTS[1:]:
            observed = _residual(h, x, index, mask, variant)
            expected = [[0., 0.] for _ in range(x.P)]
            for i, (p, off) in enumerate(zip(local, x.offsets)):
                action = "Q" if i in mask else "T"
                if action not in variant:
                    continue
                for a, bags in enumerate(p.groups):
                    legs = dict(bags).get(8, ())
                    if not legs:
                        continue
                    for c in (0, 1):
                        lhs = [vectors[u+off][c] for u, _ in legs]
                        rhs = [vectors[v+off][c] for _, v in legs]
                        if action == "T":
                            value = sum(lhs) + sum(rhs) - 2*len(legs)*vectors[a+off][c]
                        else:
                            ml, mr = fmean(lhs), fmean(rhs)
                            value = sum((u-ml)*(v-mr) for u, v in zip(lhs, rhs))
                        expected[a+off][c] = value
            err = (observed - h.new_tensor(expected)).abs().max().item()
            _require(err <= 1e-10, "U22 kernel mismatch")
            worst = max(worst, err)
            if observed.requires_grad:
                grad, = torch.autograd.grad(observed.square().mean(), h)
                _require(torch.isfinite(grad).all().item(), "non-finite U22 derivative")
            else:
                _require(not any(any(row) for row in expected), "detached U22 branch")
    return {"cases": 12, "max_absolute_error": worst}


def _controls(model, batch, items, raw, key):
    """Counterfactuals are separate post-fit forwards. They never enter the objective."""
    from jointgnn.graphs import permute
    from jointgnn.plans import seed_for
    weak = _forward(model, batch, weak=True)[0].tolist()
    moved = [permute(item, random.Random(seed_for("executor-relabel", item.key))) for item in items]
    replay = _forward(model, _batch([g for g, _ in reversed(moved)], batch[0].device))[0]
    out = []
    for item, ref, blank, (_, align), alt in zip(items, raw, weak, moved, reversed(replay.tolist())):
        other = [alt[i] for i in align]
        diff = max(abs(a-b) for a, b in zip(ref, other))
        spread = max(blank) - min(blank)
        _require(all(map(math.isfinite, blank + other)) and max(diff, spread) <= CHECK_TOL,
                 "relabel/rebatch or all-W symmetry failure")
        out.append(dict(**key, j=item.A[0], relabel_rebatch_linf=diff,
                        sign_changes=sum((a >= 0) != (b >= 0) for a, b in zip(ref, other)),
                        all_W_spread=spread, all_W_correct=_core_scores(item.labels, blank)["correct"]))
    return out


def threshold_diagnostics(rows):
    """Descriptive statistics on the fitted panel. Never calibrate the actual head."""
    # A threshold with margins > EPS exists iff the open interval is nonempty.
    gap = min(r["smallest_positive"] for r in rows) - max(r["largest_negative"] for r in rows)
    return dict(shared_threshold_gap=gap, shared_threshold_possible=int(gap > 2*EPS),
                centered_accuracy=fmean(r["centered_accuracy"] for r in rows),
                ordered_raw_fail=fmean(r["ordered_raw_fail"] for r in rows))


def _measure(model, batch, items, key, tables):
    import torch
    model.eval()
    model.trace = []
    with torch.no_grad():
        pred, run = _forward(model, batch)
        raw = pred.tolist()
        tables["transport"].extend(_transport(model.trace, items, batch[0].offsets, key))
        model.trace = None
        rows = [dict(**key, j=g.A[0], sample=g.key, word=w, requested=r,
                     covered=int(w == plan), blocked=b.count("1"), **_core_scores(g.labels, v))
                for g, w, r, b, plan, v in zip(items, run.executed, run.requested, run.blocked,
                                              batch[3], raw)]
        n = len(rows)
        correct = sum(v["correct"] for v in rows)
        _require(n == key["D"]-1 and correct == int(((pred >= 0) == batch[2].bool()).sum().item()),
                 "incorrect scoring denominator or threshold")
        tables["graphs"].extend(rows)
        controls = _controls(model, batch, items, raw, key)
        tables["summary"].append(dict(
            **key, **threshold_diagnostics(rows),
            relabel_sign_changes=sum(r["sign_changes"] for r in controls),
            all_W_threshold_anomalies=sum(r["all_W_correct"] != 2 for r in controls),
            graphs=n, edges=4*n, covered=sum(r["covered"] for r in rows),
            blocked=sum(r["blocked"] for r in rows), correct=correct, accuracy=correct/(4*n),
            accuracy_all_four=fmean(r["accuracy_all_four"] for r in rows),
            robust_order=fmean(r["robust_order"] for r in rows),
            robust_reverse=fmean(r["robust_reverse"] for r in rows),
            robust_classification=fmean(r["robust_classification"] for r in rows),
            mean_margin=fmean(r["margin"] for r in rows),
            mean_abs_margin=fmean(abs(r["margin"]) for r in rows),
            mean_abs_offset=fmean(abs(r["mean_logit"]) for r in rows),
            min_pair_gap=min(r["min_pair_gap"] for r in rows), bce=fmean(r["bce"] for r in rows),
            max_within_label=max(r["within_label_linf"] for r in rows),
            calls=sum(w.count("F") for w in run.executed), joint_witnesses=sum(run.joint_witnesses),
            extra_U22_rows_T=model.extra_work["T"], extra_U22_rows_Q=model.extra_work["Q"]))
        tables["checks"].extend(controls)
    model.train()


def _fit(folder, cfg, spec, initial, items, batch):
    import torch
    from common import atomic_csv, atomic_json, atomic_torch, seed_all
    seed_all(spec["seed"])
    model = make_executor(cfg, spec["variant"], batch[0].device, torch.float64)
    model.load_state_dict(initial, strict=True)
    _require(all(torch.equal(initial[k], p.cpu()) for k, p in model.state_dict().items()),
             "unpaired initialization")
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=cfg["lr"], foreach=False)
    labels = batch[2]
    targets = labels if spec["goal"] == "true" else torch.full_like(labels, .5)
    key = {k: spec[k] for k in ("stage", "seed", "D", "variant", "goal")}
    updates = []
    tables = {k: [] for k in ("summary", "graphs", "transport", "checks")}
    for step in range(spec["steps"] + 1):
        if step:
            opt.zero_grad(set_to_none=True)
            z, run = _forward(model, batch)
            centered = z - z.mean(dim=1, keepdim=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(centered, targets)
            _require(torch.isfinite(loss).item(), "non-finite centered BCE")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"],
                                                  error_if_nonfinite=True, foreach=False)
            opt.step()
            updates.append(dict(**key, step=step, centered_bce_preupdate=loss.item(),
                                grad_preclip=norm.item(), graphs=len(items),
                                calls=sum(w.count("F") for w in run.executed),
                                joint_witnesses=sum(run.joint_witnesses),
                                extra_U22_rows_T=model.extra_work["T"],
                                extra_U22_rows_Q=model.extra_work["Q"]))
            del z, centered, loss, run
        if step in spec["snapshots"]:
            state = {k: p.cpu() for k, p in model.state_dict().items()}
            _require(all(p.isfinite().all().item() for p in state.values()), "non-finite weights")
            _measure(model, batch, items, dict(**key, step=step), tables)
            atomic_torch(folder / f"step_{step}.pt", dict(**key, step=step, executor=state))
            if step:
                atomic_csv(folder / "updates.csv", updates)
            print(f"executor D={key['D']} seed={key['seed']} {key['variant']} {key['goal']} "
                  f"step={step}/{spec['steps']}", flush=True)
    _require(len(updates) == spec["steps"], "optimizer update count mismatch")
    atomic_json(folder / "metrics.json", tables)
    return tables


def _validate_tables(tables, spec):
    d, snaps = spec["D"], spec["snapshots"]
    _require(set(tables) == {"summary", "graphs", "transport", "checks"}, "arm table set")
    for name, rows in tables.items():
        columns = {"summary": (), "graphs": ("j",), "checks": ("j",),
                   "transport": ("j", "t", "orientation")}[name]
        expected = [(s, j, t, o)[:1+len(columns)] for s in snaps
                    for j in (range(2, d+1) if columns else [None])
                    for t in (range(1, d+1) if name == "transport" else [None])
                    for o in (("fwd", "rev") if name == "transport" else [None])]
        actual = [(r["step"], *(r[k] for k in columns)) for r in rows]
        _require(sorted(actual) == sorted(expected) and
                 all(r[k] == spec[k] for r in rows for k in ("stage", "seed", "D", "variant", "goal")),
                 f"incomplete or mismatched {name} table")
    for r in tables["summary"]:
        _require(r["graphs"] == r["covered"] == r["calls"] == d-1 and
                 r["edges"] == 4*(d-1) and r["blocked"] == 0, "arm budget or coverage mismatch")


def _arm(folder, cfg, spec, initial, items, batch):
    from common import atomic_json, check_files, read_json, sha256
    names = {f"step_{s}.pt" for s in spec["snapshots"]} | {"updates.csv", "metrics.json"}
    receipt = folder / "receipt.json"
    if receipt.exists():
        saved = read_json(receipt)
        _require(saved["spec"] == spec and set(saved["files"]) == names, "incompatible arm receipt")
        check_files(folder, saved["files"])
        tables = read_json(folder / "metrics.json")
        _validate_tables(tables, spec)
        return tables, True
    # Incomplete arms restart at the common initialization. No pickle is loaded on resume.
    tables = _fit(folder, cfg, spec, initial, items, batch)
    _validate_tables(tables, spec)
    atomic_json(receipt, dict(spec=spec, files={k: sha256(folder / k) for k in sorted(names)}))
    return tables, False


def _ordered(rows):
    """Preserve the same CSV byte order when some arms came from key-sorted JSON."""
    first = ("stage", "seed", "D", "variant", "goal", "step", "j", "t", "orientation", "metric")
    columns = [k for k in first if k in rows[0]] + sorted(set(rows[0]).difference(first))
    return [{k: row[k] for k in columns} for row in rows]


def _contrasts(summary, snaps, key):
    cells = {(r["step"], r["variant"], r["goal"]): r for r in summary}
    _require(len(cells) == len(summary) == len(snaps)*len(VARIANTS)*len(GOALS), "arm grid")
    paired, factorial = [], []
    for step in snaps:
        for metric in METRICS:
            columns = {goal: [] for goal in (*GOALS, "true_minus_half")}
            for variant in VARIANTS:
                a, b = [cells[step, variant, goal][metric] for goal in GOALS]
                init = cells[0, variant, "true"][metric]
                _require(init == cells[0, variant, "half"][metric], "unpaired initial metrics")
                paired.append(dict(**key, step=step, variant=variant, metric=metric, initial=init,
                                   true=a, half=b, true_minus_half=a-b,
                                   true_minus_init=a-init, half_minus_init=b-init))
                for goal, value in zip(columns, (a, b, a-b)):
                    columns[goal].append(value)
            for goal, (a, b, c, e) in columns.items():
                factorial.append(dict(**key, step=step, goal=goal, metric=metric,
                                      T_alone=b-a, Q_alone=c-a, T_given_Q=e-c, Q_given_T=e-b,
                                      interaction=e-b-c+a, both_minus_base=e-a))
    return paired, factorial


def _fingerprint(state):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(repr((k, str(v.dtype), tuple(v.shape))).encode())
        h.update(bytes(v.contiguous().view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


def run(out: Path, cfg: dict, seed: int, steps: int, stage: str, depth: int) -> dict:
    """Called under the central launcher's lock. One output per (stage, seed, depth, budget)."""
    snaps = _snapshots(stage, steps)
    _require(type(depth) is int and 4 <= depth <= 7 and type(seed) is int and
             seed in range(5) and seed in cfg["seeds"], "outside shallow training protocol")
    _require(cfg["val_D"] > depth and cfg["lr"] == .001 and cfg["gradient_clip"] == 5.,
             "unexpected training configuration")
    import torch
    from common import atomic_csv, atomic_json, digest, read_json, seed_all, sha256
    from jointgnn.graphs import sample
    from jointgnn.neural import Executor
    _require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and
             torch.cuda.current_device() == 0, "expected exactly one visible GPU, cuda:0")
    _require(torch.get_default_dtype() == torch.float32, "expected FP32 initialization")
    device = torch.device("cuda:0")
    seed_all(seed)
    baseline = Executor(cfg)
    initial = {k: v.double() for k, v in baseline.state_dict().items()}
    parameters = sum(p.numel() for p in baseline.parameters())
    _require(parameters == 128882, "v1 executor parameter count changed")
    items = [sample(depth, (j,), "base") for j in range(2, depth+1)]
    batch = _batch(items, device)
    key = dict(stage=stage, seed=seed, D=depth)
    protocol = dict(**key, steps=steps, snapshots=snaps, cfg=cfg, k=1, slack=0,
                    source_sha256=sha256(Path(__file__)), initial_sha256=_fingerprint(initial),
                    graphs=[g.key for g in items], words=batch[3], parameters=parameters,
                    optimization="full-batch centered BCE, Adam, FP64 from FP32 initialization",
                    raw_threshold="z >= 0", order_strictly_above=EPS, check_tolerance=CHECK_TOL,
                    scope="single-depth training diagnostics on the fitted graphs only")
    protocol_path = out / "executor_protocol.json"
    if protocol_path.exists():
        _require(read_json(protocol_path) == protocol, "executor output belongs to another run")
    else:
        _require(not (out / "arms").exists(), "missing protocol for existing arms")
        atomic_json(protocol_path, protocol)
    kernel = _kernel_check(items, device)
    tables = {k: [] for k in ("summary", "graphs", "transport", "checks")}
    reused = 0
    for variant in VARIANTS:
        for goal in GOALS:
            spec = dict(**key, variant=variant, goal=goal, steps=steps, snapshots=snaps,
                        protocol_sha256=digest(protocol))
            folder = out / "arms" / f"{variant.replace('+', '')}_{goal}"
            arm, cached = _arm(folder, cfg, spec, initial, items, batch)
            reused += int(cached)
            for name, rows in arm.items():
                tables[name].extend(rows)
    initial_logits = {}
    for r in tables["graphs"]:
        if r["step"] == 0:
            scores = tuple(r[f"z{i}"] for i in range(4))
            at = r["variant"], r["j"]
            _require(scores == initial_logits.setdefault(at, scores), "unpaired initial logits")
    tables["paired"], tables["factorial"] = _contrasts(tables["summary"], snaps, key)
    for name, rows in tables.items():
        atomic_csv(out / (name + ".csv"), _ordered(rows))
    total = len(VARIANTS)*len(GOALS)
    return dict(**key, steps=steps, snapshots=snaps, variants=list(VARIANTS), goals=list(GOALS),
                completed_arms=total, reused_arms=reused, optimizer_steps=total*steps,
                new_optimizer_steps=(total-reused)*steps, graphs_per_step=len(items),
                parameters=parameters, kernel=kernel, initial_sha256=protocol["initial_sha256"],
                scope=protocol["scope"], relabel_sign_changes=sum(r["sign_changes"] for r in tables["checks"]),
                all_W_threshold_anomalies=sum(r["all_W_correct"] != 2 for r in tables["checks"]))
