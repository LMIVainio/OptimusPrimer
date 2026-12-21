"""
batch_benchmark.py — run OptimusPrimer and primer3 across a set of promoters,
score the primers you have already tried, and report where the two tools diverge.

Input: a folder of GenBank (.gb/.gbk) files exported from Benchling, one per
construct. Each record needs a CDS feature (to locate the ATG); a promoter
feature is used if present, otherwise everything upstream of the CDS is treated
as promoter. Existing primer_bind features are scored as "tried" primers.

    python batch_benchmark.py --gb-dir ./benchling_export --script OptimusPrimer_00.py

Outputs per_primer.csv, per_promoter.csv, and a console divergence summary.

Requires: primer3-py, viennarna, biopython, pandas
"""
import argparse, ast, glob, os, statistics as st, sys, types, warnings
import numpy as np, pandas as pd, primer3
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp as mt

warnings.filterwarnings("ignore", category=FutureWarning)

PROMOTER_KEYS = ("promoter", "prom", "5'utr", "upstream", "regulatory")
CDS_KEYS      = ("cds", "gene", "orf", "coding", "mrna")
PRIMER_KEYS   = ("primer", "primer_bind")


# ------------------------------------------------------------------ loading
TOOL_TM = None          # set by load_optimusprimer; the tool's OWN Tm function
TOOL_TM_NAME = "Tm_NN"


def _clean_path(path):
    """Strip trailing separators and give a readable error instead of OSError 22.

    PowerShell tab-completion and bash-style line continuations both leave a trailing
    backslash, which turns a file path into something open() rejects with
    'Invalid argument'."""
    p = str(path).strip().strip('"').strip("'").rstrip("/\\")
    if not os.path.exists(p):
        raise SystemExit(f"--script: no such file: {p!r}\n"
                         f"  (cwd is {os.getcwd()})")
    if os.path.isdir(p):
        raise SystemExit(f"--script expects a file, but {p!r} is a directory.")
    return p


def _notebook_source(path):
    """Concatenate the code cells of a .ipynb, dropping IPython magics/shell lines."""
    import json
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)
    out = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        for line in c.get("source", []):
            st = line.lstrip()
            if st.startswith("%") or st.startswith("!"):
                continue
            out.append(line)
        out.append("\n")
    return "".join(out)


def load_optimusprimer(path):
    """Import function defs from OptimusPrimer (.py or .ipynb) without running its
    top-level pipeline, and work out which Tm function that version actually uses.

    v00 (.py) calls Bio.SeqUtils MeltingTemp.Tm_NN with DNA_NN4 throughout.
    v10 (.ipynb) adds get_melting_temp(), a hand-rolled nearest-neighbour melting()
    plus an Owczarzy magnesium correction, and calls that instead. Every threshold in
    CONSTRAINTS is expressed on whichever scale that version uses, so the harness has
    to follow suit or every comparison is off by several degrees."""
    global TOOL_TM, TOOL_TM_NAME
    path = _clean_path(path)
    src = (_notebook_source(path) if str(path).endswith(".ipynb")
           else open(path, encoding="utf-8").read())
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            keep.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            seg = ast.get_source_segment(src, node)
            if "params_load" in seg:
                keep.append(seg)
    mod = types.ModuleType("op_funcs")
    import math as _math
    mod.__dict__.setdefault("math", _math)
    exec(compile("\n\n".join(keep), "op_funcs", "exec"), mod.__dict__)
    if hasattr(mod, "get_melting_temp"):
        TOOL_TM = lambda s: mod.get_melting_temp(s, method="custom")
        TOOL_TM_NAME = "get_melting_temp(custom)"
    else:
        TOOL_TM = lambda s: mt.Tm_NN(s, nn_table=mt.DNA_NN4)
        TOOL_TM_NAME = "Tm_NN(DNA_NN4)"
    return mod


def _qual(feat, *keys):
    for k in keys:
        if k in feat.qualifiers:
            v = feat.qualifiers[k]
            return (v[0] if isinstance(v, list) else v)
    return None


def _feature_name(feat):
    return _qual(feat, "label", "gene", "standard_name", "product", "note") or feat.type


def split_adapter(oligo):
    """Split an oligo on the lowercase/uppercase convention: lowercase = cloning
    adapter, uppercase = template-annealing core. Returns (adapter, core).

    Handles adapter on the 5' side (the normal case) and tolerates trailing
    lowercase. An all-uppercase oligo yields ('', oligo); an all-lowercase one is
    treated as having no adapter, since we cannot tell which part anneals."""
    if not oligo:
        return "", ""
    if oligo.isupper() or oligo.islower():
        return "", oligo.upper()
    i = 0
    while i < len(oligo) and oligo[i].islower():
        i += 1
    j = len(oligo)
    while j > i and oligo[j - 1].islower():
        j -= 1
    return oligo[:i] + oligo[j:], oligo[i:j].upper()


def resolve_adapter(oligo, template, start, end, strand):
    """Decide what part of an oligo is cloning adapter.

    The lowercase=adapter convention is ambiguous here, because these genome
    exports are themselves mixed case: the promoter is uppercase and the gene body
    lowercase, so a primer annealing inside the gene arrives all-lowercase with no
    adapter at all. The template is the arbiter: if the whole oligo matches the
    annotated footprint, there is no adapter regardless of case."""
    if not oligo:
        return "", ""
    fp = template[start:end].upper()
    if strand != 1:
        fp = str(Seq(fp).reverse_complement())
    # whole oligo matches template -> no adapter, whatever its case
    if oligo.upper() == fp:
        return "", oligo.upper()
    # otherwise trust the case convention, then check the core against the template
    adapter, core = split_adapter(oligo)
    if core and core != fp and fp:
        # case split disagrees with the annotation; fall back to suffix matching
        if oligo.upper().endswith(fp):
            return oligo[:len(oligo) - len(fp)], fp
    return adapter, core


def extract_primer_seq(feat):
    """Benchling writes the ordered oligo into /note as 'sequence: <oligo>'.
    The feature location covers only the annealing footprint, so the note is the
    authoritative source for the full oligo including adapter."""
    for key in ("note", "sequence"):
        v = _qual(feat, key)
        if v and "sequence:" in v.lower():
            idx = v.lower().index("sequence:") + len("sequence:")
            return v[idx:].strip().split()[0] if v[idx:].strip() else ""
    return ""


def identify_adapter(op, adapter_seq):
    """Name the adapter by matching against OptimusPrimer's own ADAPTERS table."""
    if not adapter_seq:
        return "none"
    a = adapter_seq.lower()
    hits = []
    for key in ("BsaI_1", "BsaI_2", "BsaI_3", "BsaI_s", "GW_box1", "GW_box1_s",
                "GW_box2", "GW_box2_s", "GW_box3", "GW_box3_s"):
        try:
            f, r = op.get_adapters(key)
        except Exception:
            continue
        for side, ad in (("F", f), ("R", r)):
            if ad and ad.lower() == a:
                hits.append(f"{key}:{side}")
    return ",".join(hits) if hits else f"unrecognised({len(adapter_seq)}nt)"


def parse_genbank(path, coding_tail=9):
    """Yield one parsed construct per record. Handles multi-record .gb files."""
    for rec in SeqIO.parse(path, "genbank"):
        raw_seq = str(rec.seq)          # original letter case, before normalising
        seq = raw_seq.upper()
        cds = prom = first_exon = None
        gene = None
        primers = []
        for f in rec.features:
            t = f.type.lower()
            nm = str(_feature_name(f)).lower()
            if gene is None and _qual(f, "gene"):
                gene = _qual(f, "gene")
            if t == "exon" and first_exon is None:
                first_exon = int(f.location.start)
            if cds is None and t == "cds":
                cds = (int(f.location.start), int(f.location.end), int(f.location.strand or 1))
            elif prom is None and (t in PROMOTER_KEYS or any(k in nm for k in PROMOTER_KEYS)):
                prom = (int(f.location.start), int(f.location.end))
            if t in PRIMER_KEYS:
                oligo = extract_primer_seq(f)
                adapter, core = resolve_adapter(oligo, seq, int(f.location.start),
                                                int(f.location.end), int(f.location.strand or 1))
                if not core:          # no /note — fall back to the annotated footprint
                    s_, e_ = int(f.location.start), int(f.location.end)
                    core = (seq[s_:e_] if (f.location.strand or 1) == 1
                            else str(Seq(seq[s_:e_]).reverse_complement()))
                    adapter = ""
                primers.append(dict(name=str(_feature_name(f)),
                                    start=int(f.location.start), end=int(f.location.end),
                                    strand=int(f.location.strand or 1),
                                    adapter=adapter, core=core.upper(),
                                    full=(adapter + core).upper() if adapter else core.upper()))

        # ATG position: prefer an annotated CDS; otherwise the promoter feature's 3' end
        if cds is not None and cds[2] == 1:
            atg = cds[0]
            atg_source = "CDS feature"
        elif prom is not None:
            atg = prom[1]
            atg_source = "end of promoter feature"
        elif first_exon is not None:
            atg = first_exon
            atg_source = "start of first exon"
        else:
            print(f"  SKIP {rec.name}: no CDS and no promoter feature")
            continue
        if cds is not None and cds[2] != 1:
            print(f"  SKIP {rec.name}: CDS on minus strand — reverse-complement in Benchling first")
            continue
        if atg + coding_tail > len(seq):
            print(f"  SKIP {rec.name}: only {len(seq)-atg} bp downstream of the ATG, "
                  f"need {coding_tail}")
            continue

        if seq[atg:atg + 3] != "ATG":
            print(f"   ! {rec.name}: no ATG at the inferred start ({atg_source}, pos {atg}); "
                  f"found {seq[atg:atg+3]} — check the annotation")
        prom_start = prom[0] if prom else 0
        yield dict(name=rec.name or os.path.basename(path), gene=gene, record=rec,
                   full_seq=seq, raw_seq=raw_seq, promoter_seq=seq[prom_start:atg],
                   coding_seq=seq[atg:atg + coding_tail], atg=atg,
                   atg_source=atg_source, prom_start=prom_start, primers=primers)


# ------------------------------------------------------------------ geometry
def windows(promoter_seq, coding_seq, min_amplicon, r_inset, r_span):
    """Return (f_window_on_work_seq, r_window_on_rev_seq, work_seq).

    work_seq = promoter + coding tail, matching OptimusPrimer's own convention.
    The F window is capped so every pair clears min_amplicon:
        product(p) = len(work_seq) - p   =>   p <= len(work_seq) - min_amplicon
    """
    work = promoter_seq + coding_seq
    f_end = len(work) - min_amplicon
    f_window = (0, max(0, f_end))
    r_window = (len(coding_seq) - r_inset, len(coding_seq) + r_span)
    return f_window, r_window, work


def rev_to_fwd(r_window, seq_len):
    a, b = r_window
    return seq_len - b, seq_len - a


# ------------------------------------------------------------------ metrics
def tm_offset(seq, n=25, oligo_len=22):
    step = max(1, (len(seq) - oligo_len) // max(n, 1))
    ol = [seq[i:i + oligo_len] for i in range(0, max(1, len(seq) - oligo_len), step)][:n]
    ol = [o for o in ol if len(o) == oligo_len and set(o) <= set("ACGT")]
    if not ol:
        return 0.0
    return st.median(primer3.calc_tm(o, dna_conc=25, mv_conc=50, dv_conc=0)
                     - TOOL_TM(o) for o in ol)


def metrics(op, fseq, rseq=None):
    k = dict(mv_conc=50, dv_conc=0, dna_conc=25)
    d = dict(length=len(fseq),
             tm_tool=TOOL_TM(fseq),
             tm_p3=primer3.calc_tm(fseq, **k),
             gc=100 * sum(c in "GC" for c in fseq) / len(fseq),
             hairpin_p3=primer3.calc_hairpin(fseq, **k).dg / 1000,
             homodimer_p3=primer3.calc_homodimer(fseq, **k).dg / 1000,
             homodimer_vienna=op.dimer_min_mfe(fseq),
             gc_clamp=int(fseq[-1] in "GC"),
             max_homopolymer=_polyx(fseq))
    if rseq:
        d["heterodimer_p3"] = primer3.calc_heterodimer(fseq, rseq, **k).dg / 1000
        d["heterodimer_vienna"] = op.dimer_min_mfe(fseq, rseq)
    return d


def _polyx(s):
    best = run = 1
    for a, b in zip(s, s[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def op_verdict(op, primer_seq, C):
    """Which of OptimusPrimer's hard filters would reject this primer."""
    import RNA
    fails = []
    if primer_seq[-1] not in "GC":
        fails.append("3' end not G/C")
    tm = TOOL_TM(primer_seq)
    if tm < C["tm_threshold"]:
        fails.append(f"Tm {tm:.1f}<{C['tm_threshold']}")
    _, hp = RNA.fold(primer_seq)
    if hp < C["mfe_threshold"]:
        fails.append(f"hairpin {hp:.2f}<{C['mfe_threshold']}")
    hd = op.dimer_min_mfe(primer_seq)
    if hd < C["mfe_threshold"]:
        fails.append(f"homodimer {hd:.2f}<{C['mfe_threshold']}")
    if len(primer_seq) < C["min_length"] or len(primer_seq) > C["max_length"]:
        fails.append(f"length {len(primer_seq)} outside "
                     f"{C['min_length']}-{C['max_length']}")
    return "; ".join(fails)


def p3_accept(template, primer, is_reverse, mode="matched", C=None, off=0.0):
    """Ask primer3 whether it would accept ONE primer, with no partner required.

    mode="default"  -> primer3's own stock limits. This is the real question: would
                       the established tool accept this oligo at all? Note primer3
                       defaults to PRIMER_MAX_SIZE=25 and PRIMER_GC_CLAMP=0, so it
                       rejects long primers and does not require a 3' G/C at all.
    mode="matched"  -> OptimusPrimer's limits translated into primer3 terms, so the
                       penalty is comparable with primer3's own picks.

    Returns (accepted, penalty, reason).
    """
    g = {"PRIMER_TASK": "check_primers",
         "PRIMER_PICK_LEFT_PRIMER": 0 if is_reverse else 1,
         "PRIMER_PICK_RIGHT_PRIMER": 1 if is_reverse else 0,
         "PRIMER_PICK_INTERNAL_OLIGO": 0}
    if mode == "matched":
        C = C or {}
        g.update({"PRIMER_MIN_SIZE": C.get("min_length", 18),
                  "PRIMER_MAX_SIZE": min(C.get("max_length", 36), 36),
                  "PRIMER_OPT_SIZE": C.get("length_opt", 20),
                  # 0.5 C of slack: find_primers() stops growing the window the moment
                  # Tm >= tm_threshold, so many primers sit within a rounding error of
                  # the floor. Putting primer3's floor at exactly the same value fails
                  # them on arithmetic rather than on quality.
                  "PRIMER_MIN_TM": C.get("tm_threshold", 50) + off - 0.5,
                  "PRIMER_OPT_TM": C.get("tm_threshold", 50) + off + 2,
                  "PRIMER_MAX_TM": C.get("tm_threshold", 50) + off + 12,
                  "PRIMER_MIN_GC": 0, "PRIMER_MAX_POLY_X": 30,
                  "PRIMER_DNA_CONC": 25, "PRIMER_SALT_MONOVALENT": 50,
                  "PRIMER_SALT_DIVALENT": 0})
    sa = {"SEQUENCE_ID": "chk", "SEQUENCE_TEMPLATE": template}
    sa["SEQUENCE_PRIMER_REVCOMP" if is_reverse else "SEQUENCE_PRIMER"] = primer
    try:
        r = primer3.bindings.design_primers(seq_args=sa, global_args=g)
    except OSError as e:
        return False, np.nan, f"primer3 error: {e}"
    side = "RIGHT" if is_reverse else "LEFT"
    if r.get(f"PRIMER_{side}_NUM_RETURNED", 0):
        return True, r.get(f"PRIMER_{side}_0_PENALTY", np.nan), ""
    return False, np.nan, r.get(f"PRIMER_{side}_EXPLAIN", "").strip()


def p3_scores(template, primer, is_reverse, C, off):
    """Both acceptance tiers at once, as flat columns."""
    ok_d, pen_d, why_d = p3_accept(template, primer, is_reverse, "default")
    ok_m, pen_m, why_m = p3_accept(template, primer, is_reverse, "matched", C, off)
    return dict(p3_accepts_default=ok_d, p3_penalty_default=pen_d, p3_reason_default=why_d,
                p3_accepts_matched=ok_m, p3_penalty_matched=pen_m, p3_reason_matched=why_m)



def p3_verdict(seq, fseq, rseq, opt_tm, opt_product):
    res = primer3.bindings.design_primers(
        seq_args={"SEQUENCE_ID": "chk", "SEQUENCE_TEMPLATE": seq,
                  "SEQUENCE_PRIMER": fseq, "SEQUENCE_PRIMER_REVCOMP": rseq},
        global_args={"PRIMER_TASK": "check_primers", "PRIMER_MIN_SIZE": 15,
                     "PRIMER_MAX_SIZE": 36, "PRIMER_OPT_SIZE": 20,
                     "PRIMER_MIN_TM": 35, "PRIMER_MAX_TM": 80, "PRIMER_OPT_TM": opt_tm,
                     "PRIMER_MIN_GC": 0, "PRIMER_MAX_POLY_X": 30,
                     "PRIMER_PRODUCT_SIZE_RANGE": [[200, 6000]],
                     "PRIMER_PRODUCT_OPT_SIZE": opt_product,
                     "PRIMER_DNA_CONC": 25, "PRIMER_SALT_MONOVALENT": 50,
                     "PRIMER_SALT_DIVALENT": 0})
    if res.get("PRIMER_PAIR_NUM_RETURNED", 0):
        return res["PRIMER_PAIR_0_PENALTY"], ""
    return np.nan, f"L:{res.get('PRIMER_LEFT_EXPLAIN','')} R:{res.get('PRIMER_RIGHT_EXPLAIN','')}"


# ------------------------------------------------------------------ feasibility
def max_reachable_tm(region, max_len):
    """Highest Tm obtainable anywhere in the region at <= max_len. If this is below
    tm_threshold the search cannot return anything, whatever else is configured."""
    best = -99
    for i in range(0, max(1, len(region) - max_len)):
        sub = region[i:i + max_len]
        if len(sub) == max_len and set(sub) <= set("ACGT"):
            best = max(best, TOOL_TM(sub))
    return best


# ------------------------------------------------------------------ tool runs
def run_op(op, work, f_window, r_window, C, adapter_f="", adapter_r=""):
    rev = op.reverse_complement(work)
    f = op.find_primers(work, search_region=f_window, id_str="fwd_",
                        adapter_seq=adapter_f, CONSTRAINTS=C)
    r = op.find_primers(rev, search_region=r_window, id_str="rev_",
                        adapter_seq=adapter_r, return_reverse_coordinates=True, CONSTRAINTS=C)
    if len(f) == 0 or len(r) == 0:
        return pd.DataFrame(), len(f), len(r)
    pairs = op.find_primer_pairs(f, r, C, r_id="rev_", f_id="fwd_")
    return (pairs if isinstance(pairs, pd.DataFrame) else pd.DataFrame()), len(f), len(r)


def run_p3(work, f_window, r_fwd, C, off, n_return=10):
    g = {"PRIMER_MIN_SIZE": C["min_length"], "PRIMER_OPT_SIZE": C["length_opt"],
         "PRIMER_MAX_SIZE": min(C["max_length"], 36),
         "PRIMER_MIN_TM": C["tm_threshold"] + off,
         "PRIMER_OPT_TM": C["tm_threshold"] + off + 2,
         "PRIMER_MAX_TM": C["tm_threshold"] + off + 12,
         "PRIMER_MAX_PAIR_TM_DIFF": C["tm_tolerance"],
         "PRIMER_GC_CLAMP": C["end_in_GC"],
         "PRIMER_PRODUCT_SIZE_RANGE": [[C["min_product_size"], C["max_product_size"]]],
         "PRIMER_PRODUCT_OPT_SIZE": C["opt_product_size"],
         "PRIMER_DNA_CONC": 25, "PRIMER_SALT_MONOVALENT": 50, "PRIMER_SALT_DIVALENT": 0,
         "PRIMER_MIN_GC": 0, "PRIMER_MAX_POLY_X": 30, "PRIMER_NUM_RETURN": n_return}
    return primer3.bindings.design_primers(
        seq_args={"SEQUENCE_ID": "b", "SEQUENCE_TEMPLATE": work,
                  "SEQUENCE_PRIMER_PAIR_OK_REGION_LIST":
                      [[f_window[0], f_window[1] - f_window[0],
                        r_fwd[0], r_fwd[1] - r_fwd[0]]]},
        global_args=g)


# ------------------------------------------------------------------ driver
def benchmark_record(op, rec, args):
    """Benchmark one parsed construct. Returns (primer_rows, promoter_rows).

    Split out of main() so a parallel runner can call it per gene; main() now just
    loops over this. Nothing here touches global state except the module-level
    TOOL_TM set by load_optimusprimer()."""
    primer_rows, promoter_rows = [], []

    f_window, r_window, work = windows(rec["promoter_seq"], rec["coding_seq"],
                                       args.min_amplicon, args.r_inset, args.r_span)
    r_fwd = rev_to_fwd(r_window, len(work))

    # --- guards: a record too short for the requested amplicon cannot be benchmarked ---
    if len(work) <= args.min_amplicon:
        print(f"  SKIP {rec['name']}: work sequence {len(work)} bp <= --min-amplicon "
              f"{args.min_amplicon}; shorten --min-amplicon or check the promoter annotation")
        return primer_rows, promoter_rows
    if f_window[1] - f_window[0] < 18:
        print(f"  SKIP {rec['name']}: forward window is {f_window[1]-f_window[0]} bp "
              f"(needs >= 18); promoter is only {len(rec['promoter_seq'])} bp against "
              f"--min-amplicon {args.min_amplicon}")
        return primer_rows, promoter_rows
    off = tm_offset(work)
    gc = 100 * sum(c in "GC" for c in work) / len(work)
    f_region_seq = work[slice(*f_window)]
    gc_f = (100 * sum(c in "GC" for c in f_region_seq) / len(f_region_seq)) if f_region_seq else float("nan")
    reach = max_reachable_tm(f_region_seq, min(args.max_length, 36)) if f_region_seq else float("nan")
    try:
        C0_tm = op.get_constraints("Default", 3000, 2000, 2300)["tm_threshold"]
    except Exception:
        C0_tm = 55.0

    print(f"{rec['name']}: {len(work)} bp work seq, {gc:.1f}% GC | F window {f_window} "
          f"({gc_f:.1f}% GC, max reachable Tm {reach:.1f} C) | R window fwd {r_fwd} | Tm offset {off:+.2f}")
    if reach < (args.tm_threshold if args.tm_threshold is not None else C0_tm):
        print(f"   ! F window cannot reach tm_threshold at "
              f"max_length={args.max_length}; OptimusPrimer will return nothing here")

    min_prod = min(args.min_amplicon, len(work))
    max_prod = len(work)
    C = op.get_constraints("Default",
                           max_product_size=max_prod,
                           min_product_size=min_prod,
                           opt_product_size=max(min_prod, int(0.95 * max_prod)))
    tm_thr = args.tm_threshold if args.tm_threshold is not None else C["tm_threshold"]
    C["tm_threshold"] = tm_thr
    C["tm_opt"] = tm_thr
    C["max_length"] = args.max_length
    opt_tm, opt_prod = tm_thr + off + 2, C["opt_product_size"]

    # ---- primers already tried, scored by both tools ----
    for p in rec["primers"]:
        core = p["core"]
        if not core or set(core) - set("ACGT"):
            print(f"   ! {p['name']}: unusable sequence, skipped")
            continue
        # does the annotated footprint actually match the oligo? catches stale annotations
        fp = (rec["full_seq"][p["start"]:p["end"]] if p["strand"] == 1
              else str(Seq(rec["full_seq"][p["start"]:p["end"]]).reverse_complement()))
        match = "ok" if fp.upper() == core else f"MISMATCH (template has {fp.upper()[:12]}...)"
        row = dict(promoter=rec["name"], gene=rec["gene"], source="tried",
                   adapter=(identify_adapter(op, p["adapter"]) or "no_adapter"),
                   adapter_len=len(p["adapter"]), label=p["name"],
                   orientation="F" if p["strand"] == 1 else "R",
                   start=p["start"], seq=core, full_oligo=p["full"],
                   footprint_check=match,
                   op_rejection=op_verdict(op, core, C))
        row.update(metrics(op, core))
        # tried primers may sit downstream of work_seq (e.g. in the gene body),
        # so they are checked against the whole record
        row.update(p3_scores(rec["full_seq"], core, p["strand"] != 1, C, off))
        if p["adapter"]:
            full_m = metrics(op, p["full"])
            row.update({f"full_{k}": v for k, v in full_m.items()})
        primer_rows.append(row)

    # ---- both tools, per adapter set ----
    best_f, op_sets = {}, {}
    for aset in [a.strip() for a in args.adapters.split(",") if a.strip()]:
        af, ar = op.get_adapters(aset)
        # OptimusPrimer ships CONSTRAINTS presets keyed by adapter set; the
        # adapted_mfe thresholds differ per adapter, so using 'Default' with a
        # Gateway adapter rejects everything. get_constraints() has no preset for
        # some keys (BsaI_2/3, GW_box2/3) and raises UnboundLocalError there, so
        # fall back explicitly.
        try:
            Ca = op.get_constraints(aset, max_product_size=max_prod,
                                    min_product_size=min_prod,
                                    opt_product_size=max(min_prod, int(0.95 * max_prod)))
        except UnboundLocalError:
            print(f"   (no CONSTRAINTS preset for '{aset}', using Default)")
            Ca = dict(C)
        Ca["tm_threshold"] = (args.tm_threshold if args.tm_threshold is not None
                              else Ca["tm_threshold"])
        Ca["tm_opt"] = Ca["tm_threshold"]
        Ca["max_length"] = args.max_length
        pairs, nf, nr = run_op(op, work, f_window, r_window, Ca, af, ar)
        print(f"   OptimusPrimer [{aset:8s}]: {nf} F, {nr} R, {len(pairs)} pairs "
              f"(mfe {Ca['mfe_threshold']}, adapted {Ca['adapted_mfe_threshold']})")
        if not pairs.empty:
            scol = [c for c in pairs.columns if "core" in c.lower()][-1]
            for _, r in pairs.sort_values(scol, ascending=False).head(args.top).iterrows():
                fs, rs = r["Forward_seq"], r["Reverse_seq"]
                pen, why = p3_verdict(work, fs, rs, opt_tm, opt_prod)
                row = dict(promoter=rec["name"], source="OptimusPrimer",
                           adapter=("no_adapter" if aset == "None" else aset),
                           label=f"F{int(r['Forward_start'])}", orientation="F",
                           start=int(r["Forward_start"]), seq=fs, op_score=r[scol],
                           product=int(r["Product size"]), p3_penalty=pen, p3_rejection=why,
                           op_rejection="", partner_seq=rs)
                row.update(metrics(op, fs, rs))
                row.update(p3_scores(work, fs, False, Ca, off))
                primer_rows.append(row)
            top = pairs.sort_values(scol, ascending=False).head(args.top)
            best_f.setdefault(aset, int(top.iloc[0]["Forward_start"]))
            op_sets[aset] = {"starts": [int(x) for x in top["Forward_start"]],
                             "seqs": set(top["Forward_seq"])}

    p3 = run_p3(work, f_window, r_fwd, C, off, n_return=args.top)
    n_p3 = p3.get("PRIMER_PAIR_NUM_RETURNED", 0)
    print(f"   primer3                : {n_p3} pairs")
    p3_best = None
    p3_starts, p3_seqs = [], set()
    for i in range(n_p3):
        fs, rs = p3[f"PRIMER_LEFT_{i}_SEQUENCE"], p3[f"PRIMER_RIGHT_{i}_SEQUENCE"]
        if p3_best is None:
            p3_best = p3[f"PRIMER_LEFT_{i}"][0]
        p3_starts.append(p3[f"PRIMER_LEFT_{i}"][0]); p3_seqs.add(fs)
        row = dict(promoter=rec["name"], source="primer3", adapter="",
                   label=f"F{p3[f'PRIMER_LEFT_{i}'][0]}", orientation="F",
                   start=p3[f"PRIMER_LEFT_{i}"][0], seq=fs,
                   product=p3[f"PRIMER_PAIR_{i}_PRODUCT_SIZE"],
                   p3_penalty=p3[f"PRIMER_PAIR_{i}_PENALTY"], p3_rejection="",
                   op_rejection=op_verdict(op, fs, C), partner_seq=rs)
        row.update(metrics(op, fs, rs))
        row.update(p3_scores(work, fs, False, C, off))
        primer_rows.append(row)

    # ---- agreement between the two tools (no-adapter run vs primer3) ----
    ref = op_sets.get("None") or (list(op_sets.values())[0] if op_sets else None)
    shared = closest = np.nan
    verdict = "n/a"
    if ref and p3_starts:
        shared = len(ref["seqs"] & p3_seqs)
        closest = min(abs(a - b) for a in ref["starts"] for b in p3_starts)
        # how far apart are the two tools' preferred regions, in primer-lengths?
        if shared > 0:
            verdict = "identical primers in both top sets"
        elif closest <= args.max_length:
            verdict = "overlapping footprints"
        elif closest <= 200:
            verdict = "same neighbourhood"
        else:
            verdict = "different regions"
    promoter_rows.append(dict(
        promoter=rec["name"], gene=rec["gene"], work_len=len(work), gc=round(gc, 1),
        f_window_gc=round(gc_f, 1), max_reachable_tm=round(reach, 1),
        tm_offset=round(off, 2), n_tried=len(rec["primers"]),
        op_best_f_start=best_f.get("None", np.nan), p3_best_f_start=p3_best,
        divergence_bp=(abs(best_f["None"] - p3_best)
                       if ("None" in best_f and p3_best is not None) else np.nan),
        shared_primers=shared, closest_pair_bp=closest, agreement=verdict))
    print(f"   agreement: {verdict}"
          + (f" (closest pair {closest} bp, {shared} identical)" if ref and p3_starts else ""))
    print()

    return primer_rows, promoter_rows


def benchmark_file(op, path, args):
    """Parse one GenBank file and benchmark every record in it.

    `args` may be an argparse Namespace or a plain dict (the parallel runner passes a
    dict, because Namespace does not always pickle cleanly across start methods)."""
    if isinstance(args, dict):
        args = types.SimpleNamespace(**args)
    rows = []
    for rec in parse_genbank(path, args.coding_tail):
        pr, _ = benchmark_record(op, rec, args)
        rows.extend(pr)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb-dir", required=True, help="folder of GenBank files from Benchling")
    ap.add_argument("--script", required=True, help="path to OptimusPrimer_00.py")
    ap.add_argument("--adapters", default="None,BsaI_1",
                    help="comma-separated adapter sets to test, e.g. None,BsaI_1,GW_box1")
    ap.add_argument("--tm-threshold", type=float, default=None,
                    help="override tm_threshold. Leave unset to use each version's own "
                         "preset value, which is the right default: v00 ships 55 on the "
                         "Tm_NN scale, v10 ships 58 on its hotter custom scale, and those "
                         "two are the same primer. Overriding with one number for both "
                         "silently compares different targets.")
    ap.add_argument("--max-length", type=int, default=35)
    ap.add_argument("--min-amplicon", type=int, default=1800)
    ap.add_argument("--coding-tail", type=int, default=9)
    ap.add_argument("--r-inset", type=int, default=0, help="bases of coding tail the R primer may not enter")
    ap.add_argument("--r-span", type=int, default=35, help="how far upstream of ATG the R window reaches")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    op = load_optimusprimer(args.script)
    files = sorted(sum([glob.glob(os.path.join(args.gb_dir, p)) for p in ("*.gb", "*.gbk", "*.genbank")], []))
    if not files:
        sys.exit(f"no GenBank files in {args.gb_dir}")
    print(f"{len(files)} record(s)\n")

    primer_rows, promoter_rows = [], []
    constructs = []
    for path in files:
        try:
            constructs.extend(parse_genbank(path, args.coding_tail))
        except Exception as e:
            print(f"  SKIP {os.path.basename(path)}: {e}")
    print(f"{len(constructs)} construct(s) parsed")
    print(f"tool Tm function: {TOOL_TM_NAME}\n")

    for rec in constructs:
        p_rows, m_rows = benchmark_record(op, rec, args)
        primer_rows.extend(p_rows)
        promoter_rows.extend(m_rows)

    pr = pd.DataFrame(primer_rows)
    pm = pd.DataFrame(promoter_rows)

    # ---- divergence from primer3's own optimum, per promoter ----
    # penalty_gap: how much worse primer3 scores this primer than the best primer it
    #   picked itself in the same window. 0 = as good as primer3's own choice.
    # dist_to_nearest_p3: positional distance to the closest primer primer3 chose.
    if not pr.empty:
        pr["penalty_gap"] = np.nan
        pr["dist_to_nearest_p3_bp"] = np.nan
        for prom, grp in pr.groupby("promoter"):
            own = grp[grp.source == "primer3"]
            if own.empty:
                continue
            floor = own["p3_penalty_matched"].min()
            starts = [x for x in own["start"].tolist() if pd.notna(x)]
            idx = grp.index
            pr.loc[idx, "penalty_gap"] = (grp["p3_penalty_matched"] - floor).round(3)
            if starts:
                pr.loc[idx, "dist_to_nearest_p3_bp"] = [
                    (min(abs(st - t) for t in starts)
                     if (pd.notna(st) and ori == "F") else np.nan)
                    for st, ori in zip(grp["start"], grp["orientation"])]
    os.makedirs(args.outdir, exist_ok=True)
    pr.to_csv(os.path.join(args.outdir, "per_primer.csv"), index=False)
    pm.to_csv(os.path.join(args.outdir, "per_promoter.csv"), index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    print("=" * 100)
    print("PER-PROMOTER SUMMARY")
    print("  divergence_bp   = gap between the two tools' single best forward primer")
    print("  closest_pair_bp = closest any of their top picks come to each other")
    print("  shared_primers  = identical sequences appearing in both top sets")
    cols = [c for c in ("promoter", "gene", "work_len", "gc", "f_window_gc", "max_reachable_tm",
                        "n_tried", "op_best_f_start", "p3_best_f_start", "divergence_bp",
                        "closest_pair_bp", "shared_primers", "agreement") if c in pm.columns]
    print(pm[cols].to_string(index=False))
    if "n_tried" in pm.columns and (pm.n_tried == 0).any():
        n0 = int((pm.n_tried == 0).sum())
        print(f"\n  ({n0} record(s) had no annotated primers — tool-vs-tool comparison only)")

    if not pr.empty:
        print("\nMEDIAN METRICS BY SOURCE")
        cols = [c for c in ("length", "tm_tool", "gc", "homodimer_p3", "homodimer_vienna",
                            "heterodimer_p3", "p3_penalty") if c in pr.columns]
        print(pr.groupby(["source", "adapter"], dropna=False)[cols].median().round(2).to_string())

        tried = pr[pr.source == "tried"]
        if not tried.empty:
            bad = tried[tried.op_rejection.astype(bool)]
            print(f"\nTRIED PRIMERS: {len(tried)} scored, "
                  f"{len(bad)} would be rejected by OptimusPrimer's filters")
            if not bad.empty:
                print(bad[["promoter", "label", "orientation", "length", "tm_tool", "gc",
                           "op_rejection"]].to_string(index=False))

        print("\n" + "=" * 100)
        print("PRIMER3 ACCEPTANCE — would the established tool accept each primer?")
        print("  'default' = primer3 stock settings (MAX_SIZE 25, no GC clamp required)")
        print("                TM window 57-63 C on primer3's own 50 nM scale.")
        print("                NOTE: primers built to a tm_threshold below ~51 fall under")
        print("                primer3's default 57 C floor, so 'low tm' rejections at this")
        print("                tier are a threshold mismatch, not a quality judgement.")
        print("  'matched' = OptimusPrimer's constraints translated into primer3 terms")
        acc = pr.groupby(["source", "adapter"], dropna=False).agg(
            n=("seq", "size"),
            accepted_default=("p3_accepts_default", "sum"),
            accepted_matched=("p3_accepts_matched", "sum"),
            median_penalty=("p3_penalty_matched", "median"),
            median_gap=("penalty_gap", "median"),
            median_dist_bp=("dist_to_nearest_p3_bp", "median"))
        acc["pct_default"] = (100 * acc.accepted_default / acc.n).round(0)
        acc["pct_matched"] = (100 * acc.accepted_matched / acc.n).round(0)
        print(acc[["n", "accepted_default", "pct_default", "accepted_matched", "pct_matched",
                   "median_penalty", "median_gap", "median_dist_bp"]].round(2).to_string())

        rejected = pr[~pr.p3_accepts_default.astype(bool)]
        if not rejected.empty:
            print(f"\nRejected by primer3 defaults ({len(rejected)} of {len(pr)}):")
            print(rejected[["promoter", "source", "adapter", "label", "orientation",
                            "length", "tm_tool", "gc", "p3_reason_default"]].to_string(index=False))

        rejm = pr[~pr.p3_accepts_matched.astype(bool)]
        if not rejm.empty:
            print(f"\nRejected even under matched settings ({len(rejm)}):")
            print(rejm[["promoter", "source", "label", "length", "p3_reason_matched"]].to_string(index=False))

        p3rows = pr[pr.source == "primer3"]
        if not p3rows.empty:
            rej = p3rows[p3rows.op_rejection.astype(bool)]
            print(f"\nprimer3 suggestions OptimusPrimer would reject: {len(rej)}/{len(p3rows)}")
            for v, n in rej.op_rejection.value_counts().items():
                print(f"   {n:3d} x  {v}")
    print(f"\nwrote {args.outdir}/per_primer.csv and {args.outdir}/per_promoter.csv")


if __name__ == "__main__":
    main()
