"""Tables for the continual-learning study, computed from the result files alone.

    python -m lab.continual_report            # writes reports/continual.md

Every number the paper gives for continual learning comes from here.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from arena import metrics
from arena.continual import BIB_ARMS, CHANCE, LABELS, MINATAR_ARMS, MNIST_RIVALS, final_mean
from arena.runner import REPORTS

OUT = REPORTS / "continual.md"
LIFETIME = REPORTS / "phase3_lifetime.jsonl"


def rows(path: Path) -> List[dict]:
    if not path.exists():
        return []
    found = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in found if "failed" not in r]


def _all(kind: str) -> List[dict]:
    """Every row of every ``continual_{kind}*.jsonl`` file: local runs, Kaggle slices and reruns."""
    found: List[dict] = []
    for path in sorted(REPORTS.glob(f"continual_{kind}*.jsonl")):
        found += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return found


def _failed_key(row: dict) -> tuple:
    """(benchmark, arm, seed) of a failed job, read from its plan."""
    plan = row.get("plan", "")
    bench = re.search(r"benchmark='([^']+)'", plan)
    seed = re.search(r"seed=(\d+)", plan)
    return (bench.group(1) if bench else row.get("bench"), row.get("arm"),
            int(seed.group(1)) if seed else row.get("seed"))


def _key(row: dict) -> tuple:
    return (row.get("bench"), row["arm"], row["seed"], tuple(row.get("games", ())))


def results(kind: str) -> List[dict]:
    """Finished jobs, one row per (benchmark, arm, seed); a later file's row wins."""
    done: Dict[tuple, dict] = {}
    for r in _all(kind):
        if "failed" not in r:
            done[_key(r)] = r
    return list(done.values())


def unrecovered(kind: str) -> List[dict]:
    """Failed jobs that no rerun has replaced."""
    done = {_key(r)[:3] for r in results(kind)}
    return [r for r in _all(kind) if "failed" in r and _failed_key(r) not in done]


def _fmt(values: Sequence[float], digits: int = 3) -> str:
    s = metrics.summarize([v for v in values if not np.isnan(v)])
    if s.n == 0:
        return "–"
    return f"{s.mean:.{digits}f} ± {s.ci95:.{digits}f}" if s.n > 1 else f"{s.mean:.{digits}f}"


def _memory(row: dict) -> str:
    last = row["memory"][-1] if row["memory"] else {}
    if "lessons" in last:
        return f"{last['lessons'] + last['forecast']:,} moments, {last['sleeps']} sleeps"
    if "images" in last:
        return f"{last['images']:,} images"
    if "buffer" in last:
        return f"{last['buffer']:,} transitions"
    return "none"


def table(found: Iterable[dict], arms: Sequence[str], floor: Optional[Sequence[float]] = None,
          digits: int = 3) -> List[str]:
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for r in found:
        by_arm[r["arm"]].append(r)
    lines = ["| Arm | Seeds | ACC | BWT | FWT | Kept share | Memory at the end |",
             "|---|---|---|---|---|---|---|"]
    for arm in arms:
        got = sorted(by_arm.get(arm, []), key=lambda r: r["seed"])
        if not got:
            continue
        acc = [final_mean(r) for r in got]
        square = [r for r in got if len(r["r"]) == len(r["r"][0])]
        bwt = [metrics.backward_transfer(r["r"]) for r in square]
        fwt = [metrics.forward_transfer(r["r"], r["before"]) for r in square]
        kept = [float(np.nanmean(metrics.kept_shares(r["r"], floor or [CHANCE] * len(r["r"]))))
                for r in square]
        lines.append(f"| {LABELS.get(arm, arm)} | {len(got)} | {_fmt(acc, digits)} | {_fmt(bwt, digits)} "
                     f"| {_fmt(fwt, digits)} | {_fmt(kept, 2)} | {_memory(got[0])} |")
    return lines


def sanity(found: Sequence[dict]) -> List[str]:
    """The checks the protocol set before the runs."""
    by_arm: Dict[str, List[float]] = defaultdict(list)
    starts = []
    for r in found:
        by_arm[r["arm"]].append(final_mean(r))
        starts += r["before"]
    out = []
    if by_arm.get("joint") and by_arm.get("finetune"):
        ok = np.mean(by_arm["joint"]) >= np.mean(by_arm["finetune"])
        out.append(f"- Joint ≥ fine-tuning: {'yes' if ok else 'NO'} "
                   f"({np.mean(by_arm['joint']):.3f} vs {np.mean(by_arm['finetune']):.3f})")
    ft = [r for r in found if r["arm"] == "finetune" and len(r["r"]) == len(r["r"][0])]
    if ft:
        bwt = float(np.mean([metrics.backward_transfer(r["r"]) for r in ft]))
        out.append(f"- Fine-tuning forgets (BWT < 0): {'yes' if bwt < 0 else 'NO'} ({bwt:.3f})")
    if starts:
        out.append(f"- Scores before learning: mean {np.mean(starts):.3f}, "
                   f"range {min(starts):.3f}–{max(starts):.3f} (chance is {CHANCE} over ten digits; a Split task "
                   "tests two digits, so one fixed answer scores 0 or about 0.5 on it)")
    return out


def matrix(found: Sequence[dict], arm: str) -> List[str]:
    got = [r for r in found if r["arm"] == arm]
    if not got:
        return []
    m = np.mean([r["r"] for r in got], axis=0)
    names = [f"T{j + 1}" for j in range(m.shape[1])]
    lines = [f"Mean over {len(got)} seeds, {LABELS[arm]}: row = after learning task, column = task scored.",
             "", "| After | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| T{i + 1} | " + " | ".join(f"{v:.2f}" for v in row) + " |" for i, row in enumerate(m)]
    return lines


def lifetime() -> List[str]:
    """What the nine-world lifetime kept: the easy case, with private parts per world."""
    found = [r for r in rows(LIFETIME) if r.get("what") == "life"]
    if not found:
        return []
    lines = ["| World | Just learned | End of life | Kept |", "|---|---|---|---|"]
    order = found[0]["order"]
    for i, key in enumerate(order[:-1]):
        now = [r["scores"][i][key] for r in found]
        end = [r["scores"][-1][key] for r in found]
        kept = (np.mean(end) / np.mean(now)) if np.mean(now) else float("nan")
        lines.append(f"| {key.split(':')[1]} | {np.mean(now):.3f} | {np.mean(end):.3f} | {kept:.0%} |")
    return lines


def per_game(games: Sequence[dict], alone: Sequence[dict], arms: Sequence[str]) -> List[str]:
    """Each game's score just after it was learned, at the end of the sequence, and when a fresh
    brain played it alone through the same body; raw scores, mean over seeds."""
    order = games[0]["games"]
    rand = [r for r in games if r["arm"] == "random"]
    lines = ["| Arm | Game | Just learned | End of sequence | Alone, same body | Random |",
             "|---|---|---|---|---|---|"]
    for arm in arms:
        got = [r for r in games if r["arm"] == arm]
        if not got:
            continue
        for j, game in enumerate(order):
            just = np.mean([r["r"][j][j] for r in got])
            end = np.mean([r["r"][-1][j] for r in got])
            solo = [r["r"][0][0] for r in alone if r["arm"] == arm and r["games"] == [game]]
            floor = np.mean([r["r"][-1][j] for r in rand]) if rand else float("nan")
            solo_txt = f"{np.mean(solo):.2f} ({len(solo)})" if solo else "–"
            lines.append(f"| {LABELS.get(arm, arm)} | {game} | {just:.2f} | {end:.2f} | {solo_txt} "
                         f"| {floor:.2f} |")
    return lines


def minatar_floor(found: Sequence[dict]) -> Optional[List[float]]:
    rand = [r for r in found if r["arm"] == "random"]
    return list(np.mean([r["r"][-1] for r in rand], axis=0)) if rand else None


def main() -> None:
    mnist = results("mnist")
    everything = results("minatar")
    games = [r for r in everything if r.get("bench") == "minatar"]
    alone = [r for r in everything if r.get("bench") == "minatar-alone"]
    out = ["# Continual learning through one body", "",
           "Generated by `python -m lab.continual_report` from `reports/continual_*.jsonl`. "
           "Protocol: `docs/EVALUATION.md` §6. Mean ± 95% interval over seeds. "
           "BWT below 0 is forgetting. Kept share: part of each earlier task's lead over chance "
           "(MNIST) or random play (MinAtar) still there at the end.", ""]
    for bench, title in (("permuted", "Permuted MNIST (domain-incremental)"),
                         ("split", "Split MNIST (class-incremental)")):
        found = [r for r in mnist if r["bench"] == bench]
        if not found:
            continue
        out += [f"## {title}", "", *table(found, [*BIB_ARMS, *MNIST_RIVALS]), "", "Sanity checks:",
                *sanity(found), "", *matrix(found, "bib3base-mem200"), ""]
    if games:
        floor = minatar_floor(games)
        out += ["## MinAtar, five games through one body", "",
                *table(games, [*MINATAR_ARMS], floor, digits=2), "",
                "Raw scores differ in scale between games, so ACC above mostly measures Space Invaders; "
                "read each game on its own. Alone, same body: a fresh brain playing only that game "
                "through the shared body (seeds in brackets).", "",
                *per_game(games, alone, [*MINATAR_ARMS]), "", *matrix(games, "bib3base"), ""]
    out += ["## For contrast: the nine-world lifetime (private parts per world)", "",
            "Each world had its own nerves, muscles and memories; only the cortex cores were shared.", "",
            *lifetime(), ""]
    bad = unrecovered("mnist") + unrecovered("minatar")
    if bad:
        out += ["## Failed jobs", "", *[f"- {b.get('arm')}: {b['failed'][:200]}" for b in bad], ""]
    OUT.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
