"""
diagnose.py — explain WHY a primer search returned nothing, and what to change.

This is the part a GUI needs most and the part a tool usually lacks: "No primers found.
Try different constraints" tells the user nothing. This module answers three questions:

  1. Is the search arithmetically impossible?  (e.g. the window cannot reach tm_threshold
     at any allowed length, so no setting of the other knobs will help)
  2. Which single filter is removing the candidates?
  3. What specific change brings candidates back, with the count it would yield?

UI-independent: returns plain dicts, so it works from Streamlit, FastAPI or a notebook.

    from diagnose import diagnose_search
    report = diagnose_search(op, work_seq, f_window, r_window, CONSTRAINTS,
                             adapter_f, adapter_r, tm_fn)
    for line in report["messages"]:
        print(line["level"], line["text"])
"""
from collections import Counter


# filters are ordered cheapest-first: Tm and GC are microseconds, folding is ~0.7 ms,
# so a sweep over a 1.5 kb window stays interactive if folds only run on survivors.
def _candidates(region, C, tm_fn, min_len=None, max_len=None, tm_thr=None,
                require_gc_end=True, fold_fn=None, dimer_fn=None, adapter=""):
    """Replicate find_primers' window growth and record why each start position failed."""
    min_len = min_len or C["min_length"]
    max_len = max_len or C["max_length"]
    tm_thr = C["tm_threshold"] if tm_thr is None else tm_thr
    stats, passing = Counter(), []
    for i in range(0, len(region) - min_len + 1):
        window, tm = min_len, 0
        while window <= max_len - 1 and tm < tm_thr:
            sub = region[i:i + window]
            if len(sub) < min_len:
                break
            tm = tm_fn(sub)
            if tm < tm_thr:
                window += 1
            else:
                break
        sub = region[i:i + window]
        if len(sub) < min_len:
            continue
        stats["considered"] += 1
        if require_gc_end and sub[-1] not in "GC":
            stats["3' end not G/C"] += 1
            continue
        if tm < tm_thr:
            stats[f"Tm below {tm_thr}"] += 1
            continue
        if fold_fn is not None:
            if fold_fn(sub)[1] < C["mfe_threshold"]:
                stats["hairpin MFE too low"] += 1
                continue
            if dimer_fn(sub) < C["mfe_threshold"]:
                stats["homodimer MFE too low"] += 1
                continue
            if adapter:
                if fold_fn(adapter + sub)[1] < C["adapted_mfe_threshold"]:
                    stats["hairpin MFE too low with adapter"] += 1
                    continue
                if dimer_fn(adapter + sub) < C["adapted_mfe_threshold"]:
                    stats["homodimer MFE too low with adapter"] += 1
                    continue
        passing.append((i, sub, tm))
        stats["passing"] += 1
    return stats, passing


def max_reachable_tm(region, max_len, tm_fn):
    best, where = -999, None
    for i in range(0, max(1, len(region) - max_len)):
        sub = region[i:i + max_len]
        if len(sub) == max_len and set(sub) <= set("ACGT"):
            t = tm_fn(sub)
            if t > best:
                best, where = t, i
    return best, where


def _adapter_self_structure(adapter, C, fold_fn, dimer_fn):
    """An adapter whose own structure already breaches the adapted thresholds makes
    every primer carrying it fail, no matter what core is chosen. Worth checking first
    because the symptom (zero candidates) looks identical to a bad search region."""
    if not adapter:
        return None
    hair = fold_fn(adapter)[1]
    homo = dimer_fn(adapter)
    fatal = []
    if hair < C["adapted_mfe_threshold"]:
        fatal.append(f"its own hairpin is {hair:.1f}")
    if homo < C["adapted_mfe_threshold"]:
        fatal.append(f"its own homodimer is {homo:.1f}")
    return dict(hairpin=hair, homodimer=homo, fatal=fatal,
                threshold=C["adapted_mfe_threshold"])


def diagnose_search(op, seq, f_window, r_window, C, adapter_f="", adapter_r="",
                    tm_fn=None, sweep=True):
    """Full diagnosis. Returns dict with 'messages' (level/text/fix) and raw numbers."""
    import RNA
    fold_fn, dimer_fn = RNA.fold, op.dimer_min_mfe
    tm_fn = tm_fn or (lambda s: __import__("Bio.SeqUtils.MeltingTemp", fromlist=["x"])
                      .Tm_NN(s, nn_table=__import__("Bio.SeqUtils.MeltingTemp",
                                                    fromlist=["x"]).DNA_NN4))
    rev = op.reverse_complement(seq)
    regions = {"forward": (seq[slice(*f_window)], adapter_f),
               "reverse": (rev[slice(*r_window)], adapter_r)}
    msgs, detail = [], {}

    for side, (region, adapter) in regions.items():
        d = {}
        if len(region) < C["min_length"]:
            msgs.append(dict(level="fatal", side=side,
                             text=f"The {side} search region is {len(region)} bp, shorter than "
                                  f"the minimum primer length ({C['min_length']} bp).",
                             fix=f"Widen the {side} search region."))
            detail[side] = d
            continue

        # --- 1. is it arithmetically possible at all? ---
        reach, where = max_reachable_tm(region, min(C["max_length"], len(region)), tm_fn)
        d["max_reachable_tm"] = reach
        d["gc_percent"] = 100 * sum(c in "GC" for c in region) / len(region)
        if reach < C["tm_threshold"]:
            need = None
            for L in (30, 35, 40, 45, 50):
                if L <= len(region):
                    r2, _ = max_reachable_tm(region, L, tm_fn)
                    if r2 >= C["tm_threshold"]:
                        need = L
                        break
            fix = (f"Raise max_length to about {need}, or lower tm_threshold to "
                   f"{reach:.0f} or below." if need else
                   f"Lower tm_threshold to {reach:.0f} or below; even a "
                   f"{min(50, len(region))}-mer here cannot reach {C['tm_threshold']}.")
            msgs.append(dict(level="fatal", side=side,
                             text=f"No {side} primer can reach tm_threshold="
                                  f"{C['tm_threshold']} at max_length={C['max_length']}. "
                                  f"The hottest {C['max_length']}-mer in this region is "
                                  f"{reach:.1f} C (region is {d['gc_percent']:.0f}% GC).",
                             fix=fix))

        # --- 2. is the adapter itself the problem? ---
        ad = _adapter_self_structure(adapter, C, fold_fn, dimer_fn)
        if ad:
            d["adapter"] = ad
            if ad["fatal"]:
                msgs.append(dict(level="fatal", side=side,
                                 text=f"The {side} adapter cannot pass the adapted-MFE "
                                      f"threshold ({ad['threshold']}) on its own: "
                                      + ", ".join(ad["fatal"]) + ". Every primer carrying "
                                      "it will be rejected whatever core is chosen.",
                                 fix="Loosen adapted_mfe_threshold for this adapter set, "
                                     "or check you are using the CONSTRAINTS preset that "
                                     "matches the adapter rather than 'Default'."))

        # --- 3. which filter is actually cutting? ---
        stats, passing = _candidates(region, C, tm_fn, fold_fn=fold_fn,
                                     dimer_fn=dimer_fn, adapter=adapter)
        d["rejections"] = dict(stats)
        d["n_passing"] = len(passing)
        if not passing and stats:
            worst = max(((k, v) for k, v in stats.items()
                         if k not in ("considered", "passing")), key=lambda kv: kv[1],
                        default=None)
            if worst:
                frac = 100 * worst[1] / max(1, stats["considered"])
                msgs.append(dict(level="blocking", side=side,
                                 text=f"{side}: 0 of {stats['considered']} positions "
                                      f"survive. Largest single cause: {worst[0]} "
                                      f"({worst[1]}, {frac:.0f}%).",
                                 fix=_fix_for(worst[0], C)))
        detail[side] = d

    # --- 4. if both sides have candidates, the failure is at the pairing stage ---
    f_ok = detail.get("forward", {}).get("n_passing", 0)
    r_ok = detail.get("reverse", {}).get("n_passing", 0)
    if f_ok and r_ok:
        msgs.append(dict(level="info", side="pair",
                         text=f"Both sides have candidates ({f_ok} forward, {r_ok} reverse), "
                              "so any failure is at the pairing stage, not the search.",
                         fix="Check product size range against the distance between your "
                             "two windows, then tm_tolerance, then the heterodimer "
                             "thresholds."))
        lo = f_window[0] + C["min_length"]
        hi = len(seq) - r_window[0]
        msgs.append(dict(level="info", side="pair",
                         text=f"Achievable product sizes span roughly {hi - f_window[1]} "
                              f"to {hi - lo} bp; the configured range is "
                              f"{C['min_product_size']}-{C['max_product_size']} bp.",
                         fix="" if (hi - lo) >= C["min_product_size"] else
                             f"Lower min_product_size to about {hi - lo} or move the "
                             f"forward window further upstream."))

    # --- 5. what single change brings candidates back? ---
    if sweep and not (f_ok and r_ok):
        detail["sweep"] = {}
        for side, (region, adapter) in regions.items():
            if detail.get(side, {}).get("n_passing", 0):
                continue
            if len(region) < C["min_length"]:
                continue
            grid = {}
            for thr in sorted({C["tm_threshold"] - 6, C["tm_threshold"] - 4,
                               C["tm_threshold"] - 2, C["tm_threshold"]}):
                for mx in sorted({C["max_length"], C["max_length"] + 5,
                                  C["max_length"] + 10}):
                    st, ps = _candidates(region, C, tm_fn, max_len=mx, tm_thr=thr)
                    grid[(thr, mx)] = len(ps)       # Tm/GC only: fast
            detail["sweep"][side] = {f"tm{k[0]:g}_len{k[1]}": v for k, v in grid.items()}
            best = max(grid.items(), key=lambda kv: kv[1])
            if best[1] > 0:
                msgs.append(dict(level="suggestion", side=side,
                                 text=f"{side}: tm_threshold={best[0][0]:g} with "
                                      f"max_length={best[0][1]} would give {best[1]} "
                                      "candidates before structure filtering.",
                                 fix=f"Set tm_threshold={best[0][0]:g}, "
                                     f"max_length={best[0][1]}."))
    return dict(messages=msgs, detail=detail)


def _fix_for(cause, C):
    if "3' end" in cause:
        return ("Set end_in_GC=0. This is a cloning-primer convention; it is not required "
                "for genotyping primers, and in an AT-rich promoter it removes ~80% of "
                "positions on its own.")
    if cause.startswith("Tm below"):
        return f"Lower tm_threshold, or raise max_length above {C['max_length']}."
    if "with adapter" in cause:
        return ("Loosen adapted_mfe_threshold, or use the CONSTRAINTS preset matching "
                "this adapter set.")
    if "hairpin" in cause or "homodimer" in cause:
        return f"Loosen mfe_threshold (currently {C['mfe_threshold']})."
    return "Relax the named constraint."


def restriction_sites(seq, enzymes=None):
    """Count recognition sites per enzyme on both strands. A promoter carrying an
    internal BsaI site cannot be Golden Gate cloned with BsaI, so this is a warning the
    GUI should show before the user designs anything."""
    enzymes = enzymes or {"BsaI": ("GGTCTC", "GAGACC"),
                          "BsmBI/Esp3I": ("CGTCTC", "GAGACG"),
                          "BbsI": ("GAAGAC", "GTCTTC"),
                          "SapI": ("GCTCTTC", "GAAGAGC")}
    seq = seq.upper()
    out = {}
    for name, motifs in enzymes.items():
        hits = []
        for strand, motif in zip(("+", "-"), motifs):
            i = seq.find(motif)
            while i != -1:
                hits.append({"start": i, "end": i + len(motif) - 1, "strand": strand})
                i = seq.find(motif, i + 1)
        out[name] = sorted(hits, key=lambda h: h["start"])
    return out
