"""Summarise phase D tuning (mean best validation loss per architecture and Adam rate) and provenance."""
import collections
import glob
import json
import re
import statistics as st

ROOT = "results/variational/D-architectures"
rows = collections.defaultdict(list)
for p in glob.glob(f"{ROOT}/tuning/**/run-*.json", recursive=True):
    p = p.replace("\\", "/")
    r = json.load(open(p, encoding="utf-8"))
    lr = float(re.search(r"adam-lr([0-9.]+)", p).group(1))
    assert r["test"].get("evaluated") is False, p
    rows[(r["condition"]["architecture"], lr, r["condition"]["encoding"])].append(r["training"]["best_validation_loss"])

for arch in sorted({k[0] for k in rows}):
    print(arch)
    for lr in sorted({k[1] for k in rows if k[0] == arch}):
        ang, ph = rows[(arch, lr, "angle")], rows[(arch, lr, "phase")]
        print(f"  | {lr} | {len(ang) + len(ph)} | {st.mean(ang):.4f} | {st.mean(ph):.4f} | {st.mean(ang + ph):.4f} |")

prov = collections.Counter()
for m in glob.glob(f"{ROOT}/**/manifest.json", recursive=True):
    d = json.load(open(m, encoding="utf-8"))
    pv = d["provenance"]
    prov[(pv.get("git_revision", "")[:7], (pv.get("uncommitted_diff_sha256") or "")[:10],
          (pv.get("untracked_code_sha256") or "")[:10], d.get("status"))] += 1
for k, v in sorted(prov.items()):
    print(v, k)
