# Reports

Every measurement behind BIB-3's claims, kept as it was produced: one JSON line per run (world, seed,
final score, learning curve, seconds). Failed trials are kept alongside the ones that were adopted.

| File | What it holds |
|---|---|
| `stage4.md` | The benchmark tables and their limits; start here |
| `stage4_b30cf1d.jsonl` | The current brain on all 15 worlds, seeds 0-2 |
| `stage4.jsonl` | The rivals' runs and the earlier brain's (`0d4668d`) |
| `sealed.jsonl` | The held-back worlds, opened once |
| `phase4_notes.md` | The Stage 4 trial log: every change, the rule it had to pass, and the result |
| `phase4_*.jsonl` | The runs behind each Stage 4 trial |
| `phase3_*.jsonl` | Stage 3: memory, planning, sleep, lifetime and scaling studies |
| `phase3_scaling*.jsonl` | Local learning rule against backprop on text, by depth |
| `phase3_lifetime.jsonl` | One brain through nine worlds in sequence |
| `phase2_*.jsonl`, `probes_*.jsonl` | Stage 2: removing backprop, families of small worlds |
| `phase0*`, `phase1*` | The Arena's first baselines and the first brains, with their notes |

Earlier stages describe earlier versions of the brain; the git history ties each to its code.
