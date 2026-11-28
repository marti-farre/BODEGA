"""Shared helpers for the v2 evaluation protocol (ACL 2027 resubmission).

Used by BODEGA/runs/attack.py (static defences) and by
macabeu/runs/eval_online.py + eval_defense_agent.py (MACABEU), so that every
row of the results table is produced under the same rules:

  * every example of the attack split is attacked (no skipping);
  * success = the attacker returned an example that changes the (defended)
    victim's original decision, as checked by OpenAttack -- BODEGA's definition;
  * every attack is capped at the same number of victim queries
    (utils.limited_attacker.LimitedAttacker);
  * per-example scores are written next to the result file (bootstrap CIs);
  * one integer --seed drives all global RNGs.
"""
import csv
import random

import numpy as np
import torch


def subset_indices(n, split, limit):
    """Indices of the examples to use, identical in every script.

    attack split: the first ``limit`` examples (old behaviour of --limit).
    dev split: a fixed random subset (RandomState(0)), since dev files may be sorted by label.
    Returns None when all examples are used.
    """
    if limit is None or limit >= n:
        return None
    if split == 'dev':
        return sorted(int(k) for k in np.random.RandomState(0).permutation(n)[:limit])
    return list(range(limit))


def set_global_seeds(seed):
    """Seed python/numpy/torch global RNGs (attackers such as Genetic use them)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def per_example_path(result_path):
    """results_X.txt -> perex_X.tsv in the same directory."""
    name = result_path.name
    if name.startswith("results_"):
        name = "perex_" + name[len("results_"):]
    return result_path.with_name(name.rsplit(".", 1)[0] + ".tsv")


def write_per_example(path, scorer, labels=None, queries=None):
    """Write one row per attacked example, in attack order.

    Requires scorer.compute() to have been called (it fills scorer.per_example).
    """
    rows = scorer.per_example
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["idx", "label", "success", "semantic", "character", "bodega", "queries"])
        for i, (succ, sem, char, b) in enumerate(rows):
            lab = labels[i] if labels is not None and i < len(labels) else ""
            q = queries[i] if queries is not None and i < len(queries) else ""
            w.writerow([i, lab, int(succ), sem, char, b, q])
