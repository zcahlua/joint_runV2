"""P5-C. Train only a fresh policy, then evaluate locked policies in a separate invocation.

The caller holds the run lock and verifies the source, device and protocol. All
rollouts, including the auxiliary audits, use the frozen v1 implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from common import (atomic_csv, atomic_json, atomic_torch, check_files, digest, read_json,
                    seed_all, sha256)
from jointgnn import graphs, plans


DEVICE = "cuda:0"
LEARNED = ("preview_sup", "preview_pg", "online_sup", "online_pg")
CONTROLS = ("weak", "early", "late", "balanced", "selected", "random", "oracle", "hand_online")
CHECKPOINTS = ("best", "final")
FIT_FILES = ("steps.csv", "validation.csv", "exploration.csv", "best.pt", "final.pt")
TOL = 2e-3
VALIDATE_EVERY = 25
MISS = math.log(2)
HIT = math.log1p(math.exp(-1))


def _copy(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _signature(model):
    import torch
    h = hashlib.sha256()
    for key, val in sorted(model.state_dict().items()):
        h.update(repr((key, str(val.dtype), tuple(val.shape))).encode())
        h.update(bytes(val.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


def _frozen(model, expected):
    if (model.training or any(p.requires_grad or p.grad is not None for p in model.parameters())
            or _signature(model) != expected):
        raise RuntimeError("Frozen model or gradient state changed")


def _witness(cfg):
    from jointgnn import neural
    from v1_witness import fill_witness_
    executor = neural.Executor(cfg).float()
    hand = neural.Online(cfg).float()
    widths = fill_witness_(executor, hand, memory="hold")
    if widths["update"] != 128 or widths["online"] != 8:
        raise ValueError("Expected the online-capable 128-update hold construction")
    return tuple(m.requires_grad_(False).eval().to(DEVICE) for m in (executor, hand))


def _fresh(cfg, seed, method):
    from jointgnn import neural
    seed_all(plans.seed_for("p5-head", seed, method.split("_")[0]))
    policy = neural.Online(cfg) if method.startswith("online") else neural.Planner(cfg, True)
    return policy.float().to(DEVICE)


def _linear(block):
    import torch
    return sum(m.in_features * m.out_features for m in block if isinstance(m, torch.nn.Linear))


def _costs(exe, policy, x, result, read):
    """Per-graph forward costs, including online queries after exhausting the cap."""
    from jointgnn import neural
    base = sum(map(_linear, (exe.left, exe.right, exe.global_score, exe.update)))
    head, joint = _linear(exe.head) if read else 0, _linear(exe.joint)
    rows = []
    for i, word in enumerate(result.executed):
        p, witnesses = x.sizes[i], x.parts[i].left.numel()
        t, calls = len(word), word.count("F")
        route, queries = 0, 0
        if isinstance(policy, neural.Online):
            queries, route = t-1, p * (t-1) * _linear(policy.local)
        elif isinstance(policy, neural.Planner):
            queries = 1
            route = len(x.parts[i].h1) * _linear(policy.embed) + (t-1) * _linear(policy.score)
        rows.append(dict(calls=calls, unused=1-calls, pairs=p, graph_rounds=t,
                         marginal_witnesses=t*witnesses, joint_witnesses=calls*witnesses,
                         router_queries=queries, router_macs=route,
                         linear_macs=p*(t*base+head) + calls*witnesses*joint + route))
    return rows


def _forward(exe, policy, x, y, method, rounds, *, words=None, stochastic=False, teacher=None):
    import torch
    from jointgnn import neural
    # Hooks independently charge the Linear layers and the rows reaching the joint branch.
    observed = Counter()

    def charge(module, inputs, output):
        n = inputs[0].numel() // module.in_features
        observed["linear_macs"] += n * module.in_features * module.out_features
        if module is exe.joint[0]:
            observed["joint_witnesses"] += n

    hooks = [m.register_forward_hook(charge) for net in (exe, policy) if net is not None
             for m in net.modules() if isinstance(m, torch.nn.Linear)]
    try:
        mode = "online_sup" if method == "hand_online" else method
        result = neural.rollout(exe, policy, x, mode, rounds, 1, words=words,
                                stochastic=stochastic, teacher=teacher)
        scores, losses = neural.graph_losses(exe, result, y) if teacher is None else (None, None)
    finally:
        for handle in hooks:
            handle.remove()
    work = _costs(exe, policy, x, result, teacher is None)
    for key in ("linear_macs", "joint_witnesses"):
        if sum(r[key] for r in work) != observed[key]:
            raise RuntimeError(f"Observed {key} does not reconcile with executed words")
    if observed["joint_witnesses"] != sum(result.joint_witnesses):
        raise RuntimeError("Mismatch between returned and observed joint workload")
    if teacher is not None and result.executed != teacher:
        raise RuntimeError("Teacher history was not executed")
    return result, scores, losses, work


def _first(a, b):
    return next((i for i, (u, v) in enumerate(zip(a, b), 1) if u != v), None)


def _observations(items, panel, method, result, scores, losses, work, *, detailed=True):
    """Post-rollout checks only. Neither positions nor hit flags enter the task objective."""
    actions = result.logits.detach().tolist() if detailed and result.logits is not None else [None]*len(items)
    rows = []
    for i, (item, logits, loss) in enumerate(zip(items, scores.detach().tolist(), losses.detach().tolist())):
        word, request, blocked = result.executed[i], result.requested[i], result.blocked[i]
        if not (len(word) == len(request) == len(blocked) == panel.rounds and not set(request)-set("WF") and
                word[0] == request[0] == "W" and word.count("F") <= 1):
            raise RuntimeError("Illegal action trace")
        left = 1
        for op, want, flag in zip(word, request, blocked):
            deny = want == "F" and left == 0
            if flag != str(int(deny)) or op != ("W" if deny else want):
                raise RuntimeError("Budget enforcement changed")
            left -= int(op == "F")
        if len(logits) != 4 or not all(math.isfinite(v) for v in [*logits, loss]):
            raise FloatingPointError("Invalid query scores")
        j = item.A[0]
        hit = int(plans.covers(panel.D, item.A, word))
        if hit != int("F" in word[j-1:j+panel.slack]):
            raise RuntimeError("Coverage and physical call window disagree")
        correct = sum((v >= 0) == y for v, y in zip(logits, item.labels))
        signed = [(2*y-1)*v for v, y in zip(logits, item.labels)]
        error = max(abs(v-hit) for v in signed)
        loss_error = abs(loss - (HIT if hit else MISS))
        if max(error, loss_error) > TOL:
            raise FloatingPointError(f"{item.key} {word}: signed error {error}, BCE error {loss_error}")
        miss_alert = not hit and (correct != 2 or min(logits) < 0 <= max(logits)
                                  or max(logits)-min(logits) > 1e-5)
        row = dict(sample=item.key, j=j, requested=request, blocked=blocked, executed=word,
                   rejected=blocked.count("1"), covered=hit, correct=correct, accuracy=correct/4,
                   all4=int(correct == 4), edge_bce=loss, signed_min=min(signed),
                   signed_max_error=error, bce_error=loss_error, numerical_alert=int(miss_alert), **work[i])
        rows.append(row)
        if not detailed:
            continue
        expected = plans.target(panel.D, item.A, panel.slack)
        if method in ("oracle", "hand_online") and (word != expected or request != expected or correct != 4):
            raise RuntimeError(f"{method} failed the supplied-word control on {item.key}")
        if method == "hand_online" and min((1 if op == "F" else -1)*v
                for op, v in zip(expected[1:], actions[i])) < 1-TOL:
            raise RuntimeError("Constructed online action margin failed")
        row.update(call_at=word.find("F")+1 if "F" in word else None,
                   first_word_error=_first(word, expected), first_request_error=_first(request, expected),
                   request_errors=sum(a != b for a, b in zip(request, expected)), canonical_word=expected,
                   labels=json.dumps(item.labels), logits=json.dumps(logits), signed_logits=json.dumps(signed),
                   action_logits=json.dumps(actions[i]) if actions[i] is not None else None)
    if len(rows) != len(items):
        raise RuntimeError("Missing graph result")
    return rows


def _metrics(rows):
    n = len(rows)
    hits = sum(r["covered"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    hit_correct = sum(r["correct"] for r in rows if r["covered"])
    bce = fmean(r["edge_bce"] for r in rows)
    return dict(executions=n, edges=4*n, correct=correct, hits=hits, misses=n-hits,
                correct_minus_ideal=correct-2*(n+hits),
                coverage=hits/n, accuracy=correct/(4*n), all4=fmean(r["all4"] for r in rows),
                accuracy_hit=hit_correct/(4*hits) if hits else None,
                accuracy_miss=(correct-hit_correct)/(4*(n-hits)) if hits < n else None,
                edge_bce=bce, bce_identity_error=abs(bce - (MISS-(MISS-HIT)*hits/n)),
                max_bce_error=max(r["bce_error"] for r in rows),
                max_signed_error=max(r["signed_max_error"] for r in rows),
                numerical_alerts=sum(r["numerical_alert"] for r in rows),
                mean_blocked=fmean(r["rejected"] for r in rows),
                **{"mean_"+k: fmean(r[k] for r in rows) for k in (
                    "calls", "unused", "router_queries", "joint_witnesses",
                    "marginal_witnesses", "router_macs", "linear_macs")})


def _draws(seed, steps, size, smoke):
    rng = random.Random(plans.seed_for("p5-draws", seed))
    for step in range(1, steps+1):
        d = (4, 6)[step-1] if smoke else rng.randint(4, 10)
        positions = range(2, d+1) if smoke else [rng.randint(2, d) for _ in range(size)]
        yield step, plans.Panel(d), [graphs.sample(d, (j,)) for j in positions]


def _update(exe, policy, optimizer, cfg, method, items, panel, baseline):
    import torch
    from jointgnn import batch, neural
    policy.train()
    x, y = batch.pack(items, DEVICE)
    optimizer.zero_grad(set_to_none=True)
    pg = method.endswith("_pg")
    result, scores, losses, work = _forward(exe, policy, x, y, method, panel.rounds, stochastic=pg)
    if losses.requires_grad or (result.logp is not None) != pg:
        raise RuntimeError("Unexpected gradient path")
    sup = None
    if not pg:
        sup = neural.labels_from_words([plans.target(panel.D, item.A) for item in items], DEVICE)
    objective, next_baseline = neural.objective(result, losses, sup, baseline, cfg)
    if not objective.requires_grad or not torch.isfinite(objective).item():
        raise FloatingPointError("Invalid router objective")
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["gradient_clip"],
                                          error_if_nonfinite=True, foreach=False)
    optimizer.step()
    # Score the already sampled trajectory after the policy update.
    rows = _observations(items, panel, method, result, scores, losses, work, detailed=False)
    record = dict(D=panel.D, draws=len(items), sample_keys=" ".join(r["sample"] for r in rows),
                  executed=" ".join(result.executed), objective=float(objective.detach()),
                  grad_norm=float(norm), **_metrics(rows))
    if pg:
        prior = baseline if baseline is not None else 0.
        advantage = losses - prior
        logp = result.logp.detach()
        record.update(pg_prior=prior, pg_next=next_baseline, pg_loss_std=float(losses.std(unbiased=False)),
                      pg_advantage_mean=float(advantage.mean()), pg_logp_mean=float(logp.mean()),
                      pg_term=float((advantage * logp).mean()), pg_mixed=int(0 < record["hits"] < len(items)))
    else:
        record["action_bce"] = float(torch.nn.functional.binary_cross_entropy_with_logits(
            result.logits.detach(), sup))
    return record, next_baseline


def decision_margin(method, word, logits):
    """Distance to the active decision boundary, not a checkpoint criterion."""
    if len(logits) != len(word)-1 or not all(math.isfinite(v) for v in logits):
        raise ValueError("Invalid action logits")
    if method.startswith("preview"):
        top = sorted(logits, reverse=True)
        return top[0]-top[1]
    if method.startswith("online"):
        # Include the accepted call. Ignore requests after the cap is spent.
        active = word.index("F") if "F" in word else len(logits)
        return min(abs(x) for x in logits[:active])
    raise ValueError("No learned decision boundary")


def margin_stats(method, rows):
    if method not in LEARNED:
        return dict(margin_kind=None, min_action_margin=None, mean_action_margin=None)
    margins = [decision_margin(method, r["executed"], json.loads(r["action_logits"])) for r in rows]
    return dict(margin_kind="winner_gap" if method.startswith("preview") else "active_abs_logit",
                min_action_margin=min(margins), mean_action_margin=fmean(margins))


def _validate(exe, policy, method, val, word=None):
    import torch
    from jointgnn import batch
    if policy is not None:
        policy.eval()
    x, y = batch.pack(val, DEVICE)
    panel = plans.Panel(11)
    with torch.no_grad():
        output = _forward(exe, policy, x, y, method, panel.rounds,
                          words=[word]*len(val) if word is not None else None)
    rows = _observations(val, panel, method, *output)
    return dict(**_metrics(rows), **margin_stats(method, rows), words=" ".join(r["executed"] for r in rows),
                logits=json.dumps([json.loads(r["logits"]) for r in rows]))


def _checked(path, identity, names):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected symlink in run outputs")
    receipt = read_json(path)
    if receipt["identity"] != identity or set(receipt["files"]) != set(names):
        raise ValueError(f"Mismatched protocol or artifacts in {path.name}")
    check_files(path.parent, receipt["files"])
    return receipt


def _stamps(root, names):
    return {name: sha256(root / name) for name in names}


def _fit(out, cfg, identity, exe, method, val):
    import torch
    smoke = val is None
    seed, steps = identity["seed"], identity["steps"]
    folder = out / "fits" / method
    tag = dict(**identity, method=method)
    if not smoke and folder.exists():
        return _checked(folder / "done.json", tag, FIT_FILES)
    policy = _fresh(cfg, seed, method)
    initial = _signature(policy)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"], foreach=False)
    seed_all(plans.seed_for("p5-actions", seed))
    history, validation, baseline, best = [], [], None, None
    for step, panel, items in _draws(seed, steps, cfg["batch"], smoke):
        row, baseline = _update(exe, policy, optimizer, cfg, method, items, panel, baseline)
        history.append(dict(seed=seed, method=method, step=step, **row))
        if not smoke and (step in (1, steps) or step % VALIDATE_EVERY == 0):
            metrics = _validate(exe, policy, method, val)
            validation.append(dict(step=step, **metrics))
            if best is None or metrics["correct"] > best["correct"]:
                best = dict(step=step, correct=metrics["correct"], state=_copy(policy),
                            signature=_signature(policy))
            print(f"P5-C {seed} {method} {step}/{steps} validation {metrics['correct']}/40 "
                  f"best step {best['step']}", flush=True)
    _frozen(exe, identity["executor_sha256"])
    final = _signature(policy)
    if final == initial or not any(r["grad_norm"] > 0 for r in history):
        raise RuntimeError(f"{method} produced no policy update")
    if smoke:
        return history
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.parent.is_symlink():
        raise ValueError("Refusing a symlink as a checkpoint directory")
    with TemporaryDirectory(prefix=".building-", dir=folder.parent) as tmp:
        at = Path(tmp)
        atomic_csv(at / "steps.csv", history)
        from exploration import summarize
        atomic_csv(at / "validation.csv", validation)
        atomic_csv(at / "exploration.csv", summarize(history, seed, method))
        atomic_torch(at / "best.pt", best["state"])
        atomic_torch(at / "final.pt", _copy(policy))
        receipt = dict(identity=tag, files=_stamps(at, FIT_FILES), best_step=best["step"],
                       best_correct=best["correct"], best_sha256=best["signature"],
                       final_sha256=final, final_correct=validation[-1]["correct"], initial_sha256=initial,
                       tie_count=sum(r["correct"]==best["correct"] for r in validation),
                       last_tie_step=max(r["step"] for r in validation if r["correct"]==best["correct"]),
                       draws_sha256=digest([r["sample_keys"] for r in history]),
                       trainable_parameters=sum(p.numel() for p in policy.parameters()),
                       validations=len(validation), nonzero_grad_steps=sum(r["grad_norm"] > 0 for r in history))
        atomic_json(at / "done.json", receipt)
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        at.rename(folder)
    return _checked(folder / "done.json", tag, FIT_FILES)


def _load(out, cfg, identity, method, checkpoint):
    if checkpoint not in CHECKPOINTS:
        raise ValueError("Unknown checkpoint")
    import torch
    folder = out / "fits" / method
    fit = _checked(folder / "done.json", dict(**identity, method=method), FIT_FILES)
    policy = _fresh(cfg, identity["seed"], method)
    if _signature(policy) != fit["initial_sha256"]:
        raise RuntimeError("The paired router initialization changed")
    state = torch.load(folder / (checkpoint+".pt"), map_location="cpu", weights_only=True)
    policy.load_state_dict(state, strict=True)
    policy.requires_grad_(False).eval()
    _frozen(policy, fit[checkpoint+"_sha256"])
    return policy, fit


def _select(exe, val):
    candidates = []
    for j in range(2, 12):
        word = plans.target(11, (j,))
        row = _validate(exe, None, "selected", val, word)
        candidates.append(dict(j=j, word=word, **row))
    if any(r["hits"] != 1 for r in candidates):
        raise RuntimeError("A D11 fixed word must cover exactly one graph")
    winner = min(candidates, key=lambda r: (-r["correct"], r["j"]))
    for row in candidates:
        row["selected"] = int(row is winner)
        row["expected_correct"] = 22
        row["threshold_discrepancy"] = row["correct"] - 22
        row["selected_equals_early"] = int(winner["j"] == 2)
    return winner["j"], candidates


def _words(method, panel, items, selected_j):
    if method in LEARNED or method == "hand_online":
        yield None
    elif method == "random":
        # Every graph receives the same uniform measure over all legal one-call words.
        for word in plans.legal_words(panel.rounds, 1, exact=True):
            yield [word]*len(items)
    else:
        yield [plans.fixed_word(method, panel, 1, A=item.A if method == "oracle" else None,
                                slots=(selected_j-1,), d0=10) for item in items]


def _permutation(exe, policy, panel, method, items, seed, rows, words):
    from jointgnn import batch
    permuted, align = zip(*(graphs.permute(item, random.Random(
        plans.seed_for("p5-permutation", seed, item.key))) for item in items))
    x, y = batch.pack(permuted, DEVICE)
    other = _forward(exe, policy, x, y, method, panel.rounds, words=words)
    replay = _observations(permuted, panel, method, *other)
    for a, b, mapping in zip(rows, replay, align):
        old, new = json.loads(a["logits"]), json.loads(b["logits"])
        diffs = [(v, new[j]) for v, j in zip(old, mapping)]
        a.update(perm_schedule_change=int(a["executed"] != b["executed"]),
                 perm_request_change=int(a["requested"] != b["requested"]),
                 perm_prediction_changes=sum((v >= 0) != (w >= 0) for v, w in diffs),
                 perm_max_delta=max(abs(v-w) for v, w in diffs),
                 perm_executed=b["executed"], perm_requested=b["requested"],
                 perm_calls=b["calls"], perm_joint_witnesses=b["joint_witnesses"],
                 perm_linear_macs=b["linear_macs"])


def _teacher(exe, policy, panel, method, items, x, meta):
    # A second, unscored forward pass after the autonomous rollout. In v1 the
    # replay blocks requests against the remaining *teacher-history* budget.
    words = [plans.target(panel.D, item.A) for item in items]
    result, _, _, work = _forward(exe, policy, x, None, method, panel.rounds, teacher=words)
    rows = []
    for i, (item, word) in enumerate(zip(items, words)):
        request = result.requested[i]
        errors = sum(u != v for u, v in zip(word, request))
        masked = "".join("W" if block == "1" else op for op, block in zip(request, result.blocked[i]))
        rows.append(dict(**meta, sample=item.key, teacher_word=word, requested=request,
                         blocked=result.blocked[i], teacher_slot_exact=int(not errors),
                         first_request_error=_first(request, word),
                         teacher_action_accuracy=1-errors/(panel.rounds-1),
                         masked_accuracy=1-sum(u != v for u, v in zip(word, masked))/(panel.rounds-1),
                         **work[i]))
    return rows


def _summary(meta, subset, rows, n):
    repeats = meta["D"]+meta["slack"]-1 if meta["method"] == "random" else 1
    counts = Counter(r["sample"] for r in rows)
    if len(counts) != n or set(counts.values()) != {repeats}:
        raise RuntimeError("Unbalanced graph weights")
    return dict(**meta, subset=subset, graphs=n, **_metrics(rows), **margin_stats(meta["method"], rows),
                perm_schedule_changes=sum(r["perm_schedule_change"] for r in rows),
                perm_request_changes=sum(r["perm_request_change"] for r in rows),
                perm_prediction_changes=sum(r["perm_prediction_changes"] for r in rows),
                perm_max_delta=max(r["perm_max_delta"] for r in rows))


def evaluation_grid():
    # Fixed controls have no checkpoint. Evaluate them once, never count them twice.
    return [(m,"control") for m in CONTROLS]+[(m,c) for c in CHECKPOINTS for m in LEARNED]


def _evaluate(cfg, seed, split, exe, policies, fits, selected_j):
    from jointgnn import batch
    from ceilings import ceilings
    unit = plans.Unit("uniform", 1, seed)
    panels = [(11, 0)] if split == "val" else [
        (d, s) for d in (12, 16, 24) for s in ((0, 1, 3, 4) if d == 12 else (0, 4))]
    summary, full, teacher = [], [], []
    for d, slack in panels:
        panel = plans.Panel(d, slack)
        population = graphs.population(unit, panel, split)
        if [v.A for v in population] != [(j,) for j in range(2, d+1)]:
            raise RuntimeError("Unexpected base-family population")
        print(f"P5-C seed {seed} {split} D={d} slack={slack}", flush=True)
        for method, checkpoint in evaluation_grid():
            policy = policies.get((method, checkpoint))
            fit = fits.get(method)
            at_step = None if fit is None else (fit["best_step"] if checkpoint=="best"
                                                 else fit["identity"]["steps"])
            meta = dict(seed=seed, split=split, D=d, slack=slack, method=method, checkpoint=checkpoint,
                        checkpoint_step=at_step, best_step=fit["best_step"] if fit else None,
                        best_ties=fit["tie_count"] if fit else None,
                        last_tie_step=fit["last_tie_step"] if fit else None,
                        clock_rounds=(d+slack)/24, clock_length_ood=int(d+slack>10),
                        first_relative_time=2/(d+slack) if method.startswith("online") else None,
                        relative_time_below_train=max(0,(d+slack-1)//5-1) if method.startswith("online") else None)
            rows = []
            for start in range(0, len(population), cfg["batch"]):
                items = population[start:start+cfg["batch"]]
                x, y = batch.pack(items, DEVICE)
                for words in _words(method, panel, items, selected_j):
                    output = _forward(exe, policy, x, y, method, panel.rounds, words=words)
                    part = _observations(items, panel, method, *output)
                    _permutation(exe, policy, panel, method, items, seed, part, words)
                    rows.extend(part)
                if method in LEARNED and slack == 0:
                    teacher.extend(_teacher(exe, policy, panel, method, items, x, meta))
            if method.startswith("preview"):
                # Equal H1 histograms must receive one shared deterministic plan.
                plans_by_h1 = {}
                for item, row in zip(population, rows):
                    key = graphs.build_structure(item.g).histogram1
                    if plans_by_h1.setdefault(key, row["executed"]) != row["executed"]:
                        raise RuntimeError("Equal anonymous H1 histories received different words")
            totals = _summary(meta, "all", rows, d-1)
            if split == "val" and fit and totals["correct"] != fit[checkpoint+"_correct"]:
                raise RuntimeError(f"{checkpoint} validation score failed replay")
            summary.append(totals)
            if d == 12:
                summary.append(_summary(meta, "middle5", [r for r in rows if 5 <= r["j"] <= 9], 5))
            full.extend(dict(**meta, **row) for row in rows)
        # Hindsight information bounds are neither model inputs nor selection criteria.
        for subset, members in [("all", population)] + (
                [("middle5", [g for g in population if 5 <= g.A[0] <= 9])] if d == 12 else []):
            bounds = ceilings(members, slack)
            for r in summary:
                if (r["D"], r["slack"], r["subset"]) != (d, slack, subset):
                    continue
                r.update(bounds)
                if r["method"].startswith("preview") and r["hits"] > bounds["H1_hits_max"]:
                    raise RuntimeError("First-round planner exceeded its exact information bound")
                if r["method"] in ("early","late","balanced","selected") and r["hits"] > bounds["fixed_hits_max"]:
                    raise RuntimeError("Fixed schedule exceeded its coverage bound")
                if subset=="all" and r["method"]=="balanced" and r["hits"] != bounds["fixed_hits_max"]:
                    raise RuntimeError("Balanced schedule missed the fixed optimum on a full panel")
    return dict(summary=summary, graphs=full, teacher=teacher)


def _csv_once(root, filename, rows):
    """Resume an interrupted publication only if the complete file is identical."""
    path = root / filename
    if path.is_symlink():
        raise ValueError("Refusing a symlink as an output")
    if path.exists():
        with TemporaryDirectory(dir=root) as tmp:
            candidate = Path(tmp) / filename
            atomic_csv(candidate, rows)
            if sha256(candidate) != sha256(path):
                raise RuntimeError(f"Refusing to overwrite a differing file {filename}")
    else:
        atomic_csv(path, rows)


def _artifacts(stage):
    if stage == "smoke":
        return ["router_smoke_steps.csv","router_smoke_controls.csv"]
    names = [f"router_{stage}_{kind}.csv" for kind in ("summary", "graphs", "teacher")]
    if stage == "train":
        names += ["router_selection.csv"]
        names += [f"fits/{method}/{file}" for method in LEARNED for file in ("done.json", *FIT_FILES)]
    return names


def run(out: Path, cfg: dict, seed: int, steps: int, stage: str) -> dict:
    """Run a fresh smoke, a matched-budget fit, or a locked-checkpoint evaluation."""
    import torch
    if stage not in ("smoke", "train", "test") or steps < 1:
        raise ValueError("Unknown P5-C stage or invalid update count")
    if cfg["val_D"] != 11 or cfg["batch"] != 16 or torch.get_default_dtype() != torch.float32:
        raise ValueError("Expected the supplied FP32 protocol with D11 validation and batch 16")
    if stage == "smoke":
        steps = min(steps, 2)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    exe, hand = _witness(cfg)
    identity = dict(schema=2, cfg_sha256=digest(cfg), seed=seed, steps=steps,
                    executor_sha256=_signature(exe), hand_sha256=_signature(hand))
    receipt_path = out / f"router_{stage}.json"
    tag = dict(**identity, stage=stage)
    if stage == "test":
        train_path = out / "router_train.json"
        prior = _checked(train_path, dict(**identity, stage="train"), _artifacts("train"))
        tag["training_sha256"] = sha256(train_path)
    if receipt_path.exists():
        return _checked(receipt_path, tag, _artifacts(stage))
    if stage == "smoke":
        rows = [r for method in LEARNED for r in _fit(out, cfg, identity, exe, method, None)]
        _csv_once(out, "router_smoke_steps.csv", rows)
        # Exercise deterministic replay, monitoring hooks, baselines, and
        # separate teacher passes on training inputs before spending a full fit.
        from jointgnn import batch
        panel = plans.Panel(4)
        items = [graphs.sample(4,(j,)) for j in range(2,5)]
        x,y = batch.pack(items,DEVICE)
        controls = []
        with torch.no_grad():
            for method in CONTROLS+LEARNED:
                policy = hand if method=="hand_online" else (
                    _fresh(cfg,seed,method).eval() if method in LEARNED else None)
                for words in _words(method,panel,items,2):
                    result = _forward(exe,policy,x,y,method,panel.rounds,words=words)
                    observed = _observations(items,panel,method,*result)
                    _permutation(exe,policy,panel,method,items,seed,observed,words)
                    controls.extend(dict(method=method,**r) for r in observed)
                if method in LEARNED:
                    _teacher(exe,policy,panel,method,items,x,dict(method=method))
        _csv_once(out,"router_smoke_controls.csv",controls)
        details = dict(updates=len(rows),checks=len(controls), methods=list(LEARNED))
    else:
        if stage == "train":
            val = graphs.population(plans.Unit("uniform", 1, seed), plans.Panel(11), "val")
            for method in LEARNED:
                _fit(out, cfg, identity, exe, method, val)
            selected_j, candidates = _select(exe, val)
            _csv_once(out, "router_selection.csv", candidates)
        else:
            selected_j = prior["selected_j"]
        policies, fits = {("hand_online","control"): hand}, {}
        for method in LEARNED:
            for checkpoint in CHECKPOINTS:
                policies[method,checkpoint], fits[method] = _load(out, cfg, identity, method, checkpoint)
        if (len({r["draws_sha256"] for r in fits.values()}) != 1 or
                any(fits[f+"_sup"]["initial_sha256"] != fits[f+"_pg"]["initial_sha256"]
                    for f in ("preview", "online"))):
            raise RuntimeError("Paired sampling or initialization mismatch")
        with torch.no_grad():
            tables = _evaluate(cfg, seed, "val" if stage == "train" else "test",
                               exe, policies, fits, selected_j)
        for method in LEARNED:
            for checkpoint in CHECKPOINTS:
                _frozen(policies[method,checkpoint], fits[method][checkpoint+"_sha256"])
        for name, rows in tables.items():
            _csv_once(out, f"router_{stage}_{name}.csv", rows)
        details = dict(selected_j=selected_j, selected_equals_early=(selected_j==2),
                       primary_checkpoint="best", sensitivity_checkpoint="final", selected_steps={k: v["best_step"] for k, v in fits.items()},
                       rows={k: len(v) for k, v in tables.items()},
                       validation_interval=VALIDATE_EVERY, methods=list(CONTROLS + LEARNED))
    _frozen(exe, identity["executor_sha256"])
    _frozen(hand, identity["hand_sha256"])
    atomic_json(receipt_path, dict(stage=stage, identity=tag, files=_stamps(out, _artifacts(stage)), **details))
    return _checked(receipt_path, tag, _artifacts(stage))
