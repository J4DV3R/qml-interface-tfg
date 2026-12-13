"""Partition-level comparison of QCNN architectures (phase D).

Pre-registered in ``results/variational/D-architectures/README.md``. The unit of
analysis is the data partition (dataset seed): metrics are first averaged over
initialization seeds inside each partition, then summarized across partitions.

Two blocks are analysed separately, each with its own Holm family per dataset:

* ``primary``: Adam, 100 steps, no early stopping;
* ``secondary``: sequential optimizer with ``patience=10``.

Within a block and dataset the comparisons are ``v1-param-pool - v1``,
``qibo - v1`` and ``qibo - v1-param-pool`` per encoding (6 comparisons): the
per-partition mean of seed-matched differences, a bootstrap CI over partitions
and a two-sided Wilcoxon signed-rank test over partitions, Holm-corrected.
Runs of other optimizers or stopping rules found under the roots are ignored,
so phase C's directory can be passed for the ``v1`` Adam runs.

It also checks that every architecture saw the same partitions (SHA-256
fingerprints of the manifests), reports each architecture against the
logistic-regression baseline per partition, and the circuit cost. With
``--phase-c`` the ``v1`` sequential ``patience=10`` runs are compared with the
patience reconstructed from phase C's full 100-step histories.

Inputs are never modified; outputs must be new files.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.analyze_partitions import holm, patience_truncation, wilcoxon
from experiments.analyze_variational_benchmark import describe, hyperparameter_label, run_values

ARCHITECTURE_ORDER = ("v1", "v1-param-pool", "qibo")
PAIRS = (("v1-param-pool", "v1"), ("qibo", "v1"), ("qibo", "v1-param-pool"))
BLOCKS = {
    "primary": {"optimizer": "adam", "patience": None, "label": "Adam, 100 pasos"},
    "secondary": {"optimizer": "sequential", "patience": 10, "label": "Secuencial, patience 10"},
}
PRIMARY = "test_accuracy"
SUMMARY_METRICS = (
    "test_accuracy",
    "test_balanced_accuracy",
    "test_f1",
    "test_mse",
    "best_validation_loss",
    "optimization_circuits_to_best",
    "optimization_circuits_total",
    "steps_completed",
    "elapsed_seconds",
)
PAIRED_METRICS = ("test_accuracy", "test_balanced_accuracy", "test_mse", "best_validation_loss",
                  "optimization_circuits_total")


def block_of(run: dict[str, Any]) -> str | None:
    config = run["training_config"]
    for name, spec in BLOCKS.items():
        if config["optimizer"] == spec["optimizer"] and config.get("patience") == spec["patience"]:
            return name
    return None


class Collection:
    """Runs keyed by (block, architecture, dataset, dataset seed, encoding, init seed)."""

    def __init__(self, roots):
        self.runs: dict[tuple, dict[str, Any]] = {}
        self.values: dict[tuple, dict[str, float]] = {}
        self.baselines: dict[tuple, dict[str, Any]] = {}
        self.fingerprints: dict[tuple, dict[str, Any]] = {}
        self.hyperparameters: dict[tuple, set[str]] = defaultdict(set)
        self.directories: list[str] = []
        self.revisions: dict[str, set[str]] = defaultdict(set)
        self.unfinished: list[str] = []
        for directory in sorted({p.parent for root in roots for p in Path(root).rglob("run-*.json")}):
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("status") != "completed":
                self.unfinished.append(str(directory))
            used = False
            for path in sorted(directory.glob("run-*.json")):
                run = json.loads(path.read_text(encoding="utf-8"))
                condition, seeds = run["condition"], run["seeds"]
                block = block_of(run)
                if block is None:
                    continue
                if condition.get("shots") is not None or condition.get("noise") or condition.get("readout_error"):
                    raise ValueError(f"{path}: phase D expects exact simulation only.")
                if not run.get("test", {}).get("evaluated_once_after_checkpoint_selection"):
                    raise ValueError(f"{path}: test was not evaluated.")
                architecture = condition.get("architecture", "v1")
                key = (block, architecture, condition["dataset"], seeds["dataset"], condition["encoding"],
                       seeds["initialization"])
                if key in self.runs:
                    raise ValueError(f"duplicate run {key}: {path}")
                run["_path"] = str(path)
                self.runs[key] = run
                self.values[key] = run_values(run)
                self.hyperparameters[(block, architecture)].add(hyperparameter_label(run))
                partition = (condition["dataset"], seeds["dataset"])
                baseline = manifest["baselines"]
                previous = self.baselines.setdefault(partition, baseline)
                if previous["logistic_regression"]["test"] != baseline["logistic_regression"]["test"]:
                    raise ValueError(f"inconsistent baselines for partition {partition}.")
                fingerprint = manifest["dataset"]["partitions"]
                known = self.fingerprints.setdefault(partition, fingerprint)
                if known != fingerprint:
                    raise ValueError(f"partition {partition} differs between manifests: {directory}")
                self.revisions[architecture].add(manifest["provenance"]["git_revision"])
                used = True
            if used:
                self.directories.append(str(directory))
        for (block, architecture), labels in self.hyperparameters.items():
            if len(labels) != 1:
                raise ValueError(f"mixed hyperparameters for {block}/{architecture}: {sorted(labels)}")

    def keys(self, **filters):
        names = ("block", "architecture", "dataset", "partition", "encoding", "seed")
        return [k for k in self.runs if all(k[names.index(n)] == v for n, v in filters.items())]

    def sorted_set(self, index, **filters):
        return sorted({k[index] for k in self.keys(**filters)})

    def architectures(self, block):
        present = set(self.sorted_set(1, block=block))
        return [a for a in ARCHITECTURE_ORDER if a in present]

    def partition_means(self, block, architecture, dataset, encoding, metric):
        out = {}
        for partition in self.sorted_set(3, block=block, dataset=dataset):
            seeds = self.sorted_set(5, block=block, architecture=architecture, dataset=dataset,
                                    partition=partition, encoding=encoding)
            if seeds:
                out[partition] = float(np.mean([
                    self.values[(block, architecture, dataset, partition, encoding, s)][metric] for s in seeds]))
        return out

    def missing(self) -> dict[str, int]:
        """Cells short of the full design: every partition seen in a block and dataset, with
        every initialization seed seen in that block, for each architecture and encoding."""
        out = {}
        for block in sorted({k[0] for k in self.runs}):
            seeds = set(self.sorted_set(5, block=block))
            for dataset in self.sorted_set(2, block=block):
                partitions = self.sorted_set(3, block=block, dataset=dataset)
                for architecture in self.architectures(block):
                    for encoding in self.sorted_set(4, block=block, dataset=dataset):
                        present = len(self.keys(block=block, architecture=architecture, dataset=dataset,
                                                encoding=encoding))
                        expected = len(partitions) * len(seeds)
                        if present != expected:
                            out[f"{block}/{architecture}/{dataset}/{encoding}"] = expected - present
        return out

    def paired(self, block, dataset, encoding, left, right, metric):
        out = {}
        for partition in self.sorted_set(3, block=block, dataset=dataset):
            seeds = sorted(set(self.sorted_set(5, block=block, architecture=left, dataset=dataset,
                                               partition=partition, encoding=encoding))
                           & set(self.sorted_set(5, block=block, architecture=right, dataset=dataset,
                                                 partition=partition, encoding=encoding)))
            if seeds:
                out[partition] = float(np.mean([
                    self.values[(block, left, dataset, partition, encoding, s)][metric]
                    - self.values[(block, right, dataset, partition, encoding, s)][metric] for s in seeds]))
        return out


def analyze(collection: Collection) -> dict[str, Any]:
    result: dict[str, Any] = {"blocks": {}, "directories": collection.directories,
                              "hyperparameters": {f"{b}/{a}": sorted(v) for (b, a), v in
                                                  collection.hyperparameters.items()},
                              "git_revisions": {a: sorted(v) for a, v in collection.revisions.items()},
                              "partitions_checked": len(collection.fingerprints)}
    for block, spec in BLOCKS.items():
        architectures = collection.architectures(block)
        if not architectures:
            continue
        out: dict[str, Any] = {"label": spec["label"], "architectures": architectures,
                               "design": [], "summaries": [], "baselines": [], "comparisons": []}
        for dataset in collection.sorted_set(2, block=block):
            encodings = collection.sorted_set(4, block=block, dataset=dataset)
            for architecture in architectures:
                for encoding in encodings:
                    keys = collection.keys(block=block, architecture=architecture, dataset=dataset, encoding=encoding)
                    partitions = {k[3] for k in keys}
                    out["design"].append({"dataset": dataset, "architecture": architecture, "encoding": encoding,
                                          "partitions": len(partitions), "runs": len(keys)})
                    summary = {"dataset": dataset, "architecture": architecture, "encoding": encoding}
                    for metric in SUMMARY_METRICS:
                        summary[metric] = describe(list(collection.partition_means(
                            block, architecture, dataset, encoding, metric).values()))
                    out["summaries"].append(summary)
                    means = collection.partition_means(block, architecture, dataset, encoding, PRIMARY)
                    logistic = {p: collection.baselines[(dataset, p)]["logistic_regression"]["test"]["accuracy"]
                                for p in means}
                    majority = {p: collection.baselines[(dataset, p)]["majority_class"]["test"]["accuracy"]
                                for p in means}
                    gap = [means[p] - logistic[p] for p in sorted(means)]
                    out["baselines"].append({
                        "dataset": dataset, "architecture": architecture, "encoding": encoding,
                        "logistic": describe(list(logistic.values())), "majority": describe(list(majority.values())),
                        "gap_vs_logistic": describe(gap),
                        "partitions_reaching_logistic": int(sum(g >= -1e-12 for g in gap)),
                    })
            family = []
            for encoding in encodings:
                for left, right in PAIRS:
                    if left not in architectures or right not in architectures:
                        continue
                    entry = {"dataset": dataset, "encoding": encoding, "left": left, "right": right, "metrics": {}}
                    for metric in PAIRED_METRICS:
                        diffs = collection.paired(block, dataset, encoding, left, right, metric)
                        values = list(diffs.values())
                        entry["metrics"][metric] = {
                            **describe(values),
                            "positive": int(sum(v > 0 for v in values)),
                            "negative": int(sum(v < 0 for v in values)),
                            "wilcoxon_p": wilcoxon(values),
                        }
                    family.append(entry)
            adjusted = holm([e["metrics"][PRIMARY]["wilcoxon_p"] for e in family])
            for entry, p in zip(family, adjusted):
                entry["metrics"][PRIMARY]["holm_p"] = p
            out["comparisons"].extend(family)
        result["blocks"][block] = out
    return result


def phase_c_check(collection: Collection, phase_c_root: Path) -> dict[str, Any]:
    """v1 sequential patience=10 runs against the patience reconstructed from phase C."""
    checks, mismatches = 0, []
    for key in collection.keys(block="secondary", architecture="v1"):
        _, _, dataset, partition, encoding, seed = key
        path = phase_c_root / dataset / f"ds{partition}" / f"sequential-{encoding}" / f"run-{encoding}-sequential-init{seed}.json"
        if not path.exists():
            continue
        reference = json.loads(path.read_text(encoding="utf-8"))
        truncated = patience_truncation(reference["training"]["history"], 10)
        run = collection.runs[key]["training"]
        same = (run["best_step"] == truncated["best_step"]
                and run["history"][-1]["step"] == truncated["stop_step"]
                and run["optimization_circuits"] == truncated["optimization_circuits_at_stop"]
                and np.allclose(np.ravel(run["best_weights"]), np.ravel(reference["training"]["history"][truncated["best_index"]]["weights"]),
                                atol=1e-12, rtol=0))
        checks += 1
        if not same:
            mismatches.append({"run": collection.runs[key]["_path"], "best_step": run["best_step"],
                               "reconstructed_best_step": truncated["best_step"],
                               "last_step": run["history"][-1]["step"], "reconstructed_stop": truncated["stop_step"]})
    return {"compared": checks, "mismatches": mismatches}


def _f(stat, digits=3, scale=1.0, signed=False):
    if not stat or stat.get("mean") is None:
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    text = fmt.format(stat["mean"] * scale).replace(".", ",")
    if stat.get("sd") is not None:
        text += " ± " + f"{stat['sd'] * scale:.{digits}f}".replace(".", ",")
    return text


def _ci(stat, digits=3, signed=True):
    if not stat or not stat.get("ci95"):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return "[" + ", ".join(fmt.format(v).replace(".", ",") for v in stat["ci95"]) + "]"


def _p(value):
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def _int(stat):
    return "—" if not stat or stat.get("mean") is None else f"{stat['mean']:,.0f}".replace(",", " ")


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# Fase D: análisis por partición de las arquitecturas", "",
             "Generado por `experiments/analyze_architectures.py` a partir de los JSON; no editar a mano.", "",
             f"- Particiones con huellas comprobadas entre arquitecturas: {result['partitions_checked']}.",
             "- Hiperparámetros por bloque y arquitectura: "
             + "; ".join(f"`{k}`: {', '.join(v)}" for k, v in sorted(result["hyperparameters"].items())) + ".",
             "- Revisiones de Git: " + "; ".join(f"`{a}`: {', '.join(r[:7] for r in v)}"
                                                  for a, v in sorted(result["git_revisions"].items())) + ".", ""]
    if result.get("missing_runs") or result.get("unfinished_invocations"):
        lines += ["**Diseño incompleto: vista previa, no es el análisis pre-registrado.** Entrenamientos que faltan: "
                  + ("; ".join(f"`{c}`: {n}" for c, n in sorted(result["missing_runs"].items())) or "ninguno")
                  + f". Invocaciones sin terminar: {len(result.get('unfinished_invocations', []))}.", ""]
    if "phase_c_check" in result:
        check = result["phase_c_check"]
        lines += [f"- Comprobación con la fase C (`v1` secuencial, patience 10 frente a la reconstrucción): "
                  f"{check['compared']} entrenamientos comparados, {len(check['mismatches'])} discrepancias.", ""]
    for block, out in result["blocks"].items():
        lines += [f"## Bloque {block}: {out['label']}", ""]
        lines += ["### Diseño", "", "| Dataset | Arquitectura | Cod. | Particiones | Entrenamientos |", "|---|---|---|---|---|"]
        for d in out["design"]:
            lines.append(f"| {d['dataset']} | `{d['architecture']}` | {d['encoding']} | {d['partitions']} | {d['runs']} |")
        lines += ["", "### Resumen por arquitectura (media ± sd sobre particiones)", "",
                  "| Dataset | Arquitectura | Cod. | Accuracy test | IC95 % | Acc. balanceada | F1 | MSE test | "
                  "Mejor val. loss | Circuitos al checkpoint | Circuitos totales | Pasos | Tiempo (s) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in out["summaries"]:
            lines.append(
                f"| {s['dataset']} | `{s['architecture']}` | {s['encoding']} | {_f(s['test_accuracy'])} | "
                f"{_ci(s['test_accuracy'], signed=False)} | {_f(s['test_balanced_accuracy'])} | {_f(s['test_f1'])} | "
                f"{_f(s['test_mse'])} | {_f(s['best_validation_loss'])} | {_int(s['optimization_circuits_to_best'])} | "
                f"{_int(s['optimization_circuits_total'])} | {_int(s['steps_completed'])} | "
                f"{_int(s['elapsed_seconds'])} |")
        lines += ["", "### Comparaciones entre arquitecturas (accuracy de test; Holm dentro de cada dataset)", "",
                  "| Dataset | Cod. | Comparación | Diferencia media | IC95 % | Particiones +/− | Wilcoxon p | Holm p |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in out["comparisons"]:
            m = c["metrics"][PRIMARY]
            lines.append(f"| {c['dataset']} | {c['encoding']} | `{c['left']}` − `{c['right']}` | "
                         f"{_f({'mean': m['mean']}, signed=True)} | {_ci(m)} | {m['positive']}/{m['negative']} | "
                         f"{_p(m['wilcoxon_p'])} | {_p(m.get('holm_p'))} |")
        lines += ["", "### Métricas secundarias de las comparaciones (diferencia media e IC95 %, sin corrección)", "",
                  "| Dataset | Cod. | Comparación | Acc. balanceada | MSE test | Mejor val. loss | Circuitos totales |",
                  "|---|---|---|---|---|---|---|"]
        for c in out["comparisons"]:
            m = c["metrics"]
            circuits = m["optimization_circuits_total"]
            lines.append(
                f"| {c['dataset']} | {c['encoding']} | `{c['left']}` − `{c['right']}` | "
                f"{_f({'mean': m['test_balanced_accuracy']['mean']}, signed=True)} {_ci(m['test_balanced_accuracy'])} | "
                f"{_f({'mean': m['test_mse']['mean']}, signed=True)} {_ci(m['test_mse'])} | "
                f"{_f({'mean': m['best_validation_loss']['mean']}, signed=True)} {_ci(m['best_validation_loss'])} | "
                f"{_int(circuits)} |")
        lines += ["", "### Frente a las referencias clásicas (accuracy de test por partición)", "",
                  "| Dataset | Arquitectura | Cod. | QCNN − logística | IC95 % | Particiones que alcanzan la logística | "
                  "Logística | Mayoritaria |", "|---|---|---|---|---|---|---|---|"]
        for b in out["baselines"]:
            lines.append(f"| {b['dataset']} | `{b['architecture']}` | {b['encoding']} | "
                         f"{_f({'mean': b['gap_vs_logistic']['mean']}, signed=True)} | {_ci(b['gap_vs_logistic'])} | "
                         f"{b['partitions_reaching_logistic']}/{b['gap_vs_logistic']['n']} | "
                         f"{_f(b['logistic'])} | {_f(b['majority'])} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="+", help="directories searched recursively for run-*.json")
    parser.add_argument("--output", required=True, help="new Markdown report path")
    parser.add_argument("--json", required=True, help="new JSON summary path")
    parser.add_argument("--phase-c", default=None, help="phase C root, to check v1 sequential patience=10 runs")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="analyse even if some cells lack runs (preview only; reported in the output)")
    args = parser.parse_args(argv)
    for path in (args.output, args.json):
        if Path(path).exists():
            raise SystemExit(f"refusing to overwrite {path}")
    collection = Collection(args.roots)
    missing = collection.missing()
    if missing and not args.allow_incomplete:
        detail = ", ".join(f"{cell}: {count}" for cell, count in sorted(missing.items()))
        raise SystemExit(f"incomplete design, missing runs per cell: {detail}")
    if collection.unfinished and not args.allow_incomplete:
        raise SystemExit("unfinished invocations (manifest status is not 'completed'): "
                         + ", ".join(collection.unfinished))
    result = analyze(collection)
    result["missing_runs"] = missing
    result["unfinished_invocations"] = collection.unfinished
    if args.phase_c:
        result["phase_c_check"] = phase_c_check(collection, Path(args.phase_c))
    Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.output).write_text(render_markdown(result), encoding="utf-8")
    print(f"Wrote {args.output} and {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
