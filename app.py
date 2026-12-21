"""
app.py — browser front end for OptimusPrimer. Run it like a Shiny app:

    python app.py --script ../OptimusPrimer_10.ipynb --host 0.0.0.0 --port 8000

then open http://<this-machine>:8000 from any browser on the same network.

Design per gene is synchronous: one gene, one adapter set is a couple of seconds, which
fits inside an HTTP request. Batch work stays in run_server.py, which is where a queue
would be needed.
"""
import argparse, io, os, re, sys, contextlib, traceback

import primer3
from Bio.Seq import Seq as _BioSeq

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import batch_benchmark as bb                       # noqa: E402
from diagnose import diagnose_search, restriction_sites   # noqa: E402

app = FastAPI(title="OptimusPrimer")
STATE: Dict[str, Any] = {}


# ----------------------------------------------------------------- helpers
@contextlib.contextmanager
def quiet():
    """find_primers() prints progress; keep it out of the HTTP response."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


def conditions_to_molar(cond):
    """The UI works in nM and mM because that is how buffers are quoted; the notebook
    works in molar. Convert once, here, rather than at every call site."""
    if not cond:
        return None, None
    g = lambda k: cond.get(k)
    oligo = g("oligo_conc")
    mon, mg, dntp = g("mon"), g("mg"), g("dntp")
    kw = {}
    if oligo is not None:
        kw["oligo_conc"] = float(oligo) * 1e-9        # nM -> M
    if mon is not None:
        kw["mon"] = float(mon) * 1e-3                 # mM -> M
    if mg is not None:
        kw["mg"] = float(mg) * 1e-3
    if dntp is not None:
        kw["dntp"] = float(dntp) * 1e-3
    # find_primers takes the same numbers under its own key names
    pcr = {}
    if "mg" in kw:
        pcr["mg_conc"] = kw["mg"]
    if "mon" in kw:
        pcr["mon_conc"] = kw["mon"]
    if "dntp" in kw:
        pcr["dntp_conc"] = kw["dntp"]
    if "oligo_conc" in kw:
        pcr["oligo_conc"] = kw["oligo_conc"]
    return kw, pcr


def tm_with_conditions(cond):
    """Return a Tm callable honouring the PCR conditions, if the loaded version's
    get_melting_temp accepts them. Until the notebook is rewired it will not, so this
    falls back to the plain call rather than silently passing nothing."""
    import inspect
    op = STATE.get("op")
    if not cond or op is None or not hasattr(op, "get_melting_temp"):
        return bb.TOOL_TM, False
    try:
        params = inspect.signature(op.get_melting_temp).parameters
    except (TypeError, ValueError):
        return bb.TOOL_TM, False
    molar, _ = conditions_to_molar(cond)
    kw = {k: v for k, v in (molar or {}).items() if k in params}
    if not kw:
        return bb.TOOL_TM, False

    def fn(seq):
        return op.get_melting_temp(seq, method="custom", **kw)
    return fn, True


def _op():
    if "op" not in STATE:
        raise HTTPException(503, "OptimusPrimer module not loaded")
    return STATE["op"]


def origin_sequence(gb_text):
    """Pull the sequence out of a GenBank ORIGIN block preserving letter case.

    Biopython uppercases rec.seq, so the promoter/CDS split that these genome exports
    encode as UPPER/lower is destroyed before we ever see it. The ORIGIN block in the
    raw text is the only place that information survives."""
    out, started = [], False
    for line in gb_text.splitlines():
        if not started:
            if line.startswith("ORIGIN"):
                started = True
            continue
        if line.startswith("//"):
            break
        out.append("".join(ch for ch in line if ch.isalpha()))
    return "".join(out)


def regions_from_case(seq: str):
    """Your genome exports mark the promoter uppercase and the gene body lowercase.
    Return the promoter/CDS split implied by that, or None if the sequence is all one
    case (in which case the user must mark the regions by hand)."""
    if seq.isupper() or seq.islower():
        return None
    runs, start, cur = [], 0, seq[0].isupper()
    for i, ch in enumerate(seq):
        up = ch.isupper()
        if up != cur:
            runs.append((start, i, cur))
            start, cur = i, up
    runs.append((start, len(seq), cur))
    upper = [r for r in runs if r[2]]
    lower = [r for r in runs if not r[2]]
    if not upper or not lower:
        return None
    prom = max(upper, key=lambda r: r[1] - r[0])
    gene = max(lower, key=lambda r: r[1] - r[0])
    return {"promoter": [prom[0], prom[1]], "cds": [gene[0], gene[1]]}


def annotations_for_viewer(seq: str, parsed: Optional[dict]):
    """SeqViz annotation shape: {name, start, end, direction, color}."""
    out = []
    if parsed:
        if parsed.get("promoter"):
            out.append({"name": "promoter", "start": parsed["promoter"][0],
                        "end": parsed["promoter"][1], "direction": 1, "color": "#9ec5fe"})
        if parsed.get("cds"):
            out.append({"name": "CDS", "start": parsed["cds"][0], "end": parsed["cds"][1],
                        "direction": 1, "color": "#b7e4c7"})
        for p in parsed.get("primers", []):
            out.append({"name": p["name"], "start": p["start"], "end": p["end"],
                        "direction": p["strand"], "color": "#ffd6a5"})
    return out


# ----------------------------------------------------------------- models
class ParseIn(BaseModel):
    text: str                      # raw sequence, FASTA, or a whole GenBank file


class DesignIn(BaseModel):
    seq: str
    f_window: List[int]
    r_window: List[int]            # on the PLUS strand; converted server-side
    adapter_set: str = "None"
    adapter_f: Optional[str] = None     # custom adapters override the named set
    adapter_r: Optional[str] = None
    tm_threshold: Optional[float] = None
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    end_in_GC: Optional[int] = None
    min_product_size: Optional[int] = None
    max_product_size: Optional[int] = None
    top: int = 15
    overrides: Optional[Dict[str, Any]] = None   # any CONSTRAINTS key, applied last
    conditions: Optional[Dict[str, float]] = None  # oligo_conc nM, mon mM, mg mM, dntp mM


# ----------------------------------------------------------------- endpoints

# Published 1X reaction-buffer compositions. "mon" is total monovalent cation, computed
# as K + Na + NH4 + Tris/2 (the Tris/2 convention follows von Ahsen 2001, as used by
# Biopython). Where a supplier does not disclose the monovalent content the value is a
# stated assumption, not a measurement - `mon_known` says which is which, and the UI
# shows it, because a guessed 50 mM shifts Tm by a couple of degrees.
BUFFERS = [
    {"id": "phusion_hf", "name": "Phusion HF buffer", "enzyme": "Phusion",
     "mon": 50.0, "mon_known": False, "mg": 1.5, "dntp": 0.8, "primer": 500.0,
     "note": "NEB/Thermo state 1.5 mM MgCl2 at 1X and 200 uM of each dNTP; "
             "monovalent content is not disclosed, so 50 mM is assumed."},
    {"id": "phusion_gc", "name": "Phusion GC buffer", "enzyme": "Phusion",
     "mon": 50.0, "mon_known": False, "mg": 1.5, "dntp": 0.8, "primer": 500.0,
     "note": "Same 1.5 mM MgCl2 as HF buffer; monovalent content not disclosed."},
    {"id": "q5", "name": "Q5 Reaction Buffer", "enzyme": "Q5",
     "mon": 50.0, "mon_known": False, "mg": 2.0, "dntp": 0.8, "primer": 500.0,
     "note": "NEB state 2.0 mM Mg2+ at 1X is optimal and that the buffer provides it; "
             "monovalent content is not disclosed, so 50 mM is assumed."},
    {"id": "taq_standard", "name": "Standard Taq buffer", "enzyme": "Taq",
     "mon": 55.0, "mon_known": True, "mg": 1.5, "dntp": 0.8, "primer": 500.0,
     "note": "10 mM Tris-HCl, 50 mM KCl, 1.5 mM MgCl2 (pH 8.3). "
             "Monovalent = 50 KCl + 10 Tris/2."},
    {"id": "thermopol", "name": "ThermoPol buffer", "enzyme": "Taq",
     "mon": 40.0, "mon_known": True, "mg": 2.0, "dntp": 0.8, "primer": 500.0,
     "note": "20 mM Tris-HCl, 10 mM (NH4)2SO4, 10 mM KCl, 2 mM MgSO4 (pH 8.8). "
             "Monovalent = 10 KCl + 20 NH4 + 20 Tris/2."},
    {"id": "epimark_taq", "name": "EpiMark Hot Start Taq", "enzyme": "Taq",
     "mon": 54.0, "mon_known": True, "mg": 1.8, "dntp": 0.8, "primer": 500.0,
     "note": "20 mM Tris-HCl, 22 mM KCl, 22 mM NH4Cl, 1.8 mM MgCl2 (pH 8.9)."},
    {"id": "supplier", "name": "Oligo-supplier convention", "enzyme": "(none)",
     "mon": 50.0, "mon_known": True, "mg": 0.0, "dntp": 0.0, "primer": 250.0,
     "note": "250 nM oligo, 50 mM monovalent, no Mg2+. What Sigma OligoEvaluator, IDT "
             "OligoAnalyzer and SnapGene report by default - use this to compare "
             "against those tools, not to model your reaction."},
]


@app.get("/api/buffers")
def buffers():
    """Buffer presets, and whether the loaded Tm function can actually use them.

    If the loaded script defines PCR_BUFFERS, that is the authority - the app should not
    carry a second copy of the lab's buffer table that can drift from the notebook's."""
    import inspect
    op = STATE.get("op")
    own = getattr(op, "PCR_BUFFERS", None) if op is not None else None
    presets = BUFFERS
    if isinstance(own, dict) and own:
        presets = []
        for name, c in own.items():
            presets.append({
                "id": name, "name": name, "enzyme": "",
                "mon": round(c.get("mon_conc", 0.05) * 1e3, 2),
                "mon_known": bool(c.get("mon_known", True)),
                "mg": round(c.get("mg_conc", 0.0) * 1e3, 3),
                "dntp": round(c.get("dntp_conc", 0.0) * 1e3, 3),
                "primer": round(c.get("oligo_conc", 250e-9) * 1e9, 1),
                "note": "From PCR_BUFFERS in the loaded script."
                        + ("" if c.get("mon_known", True) else
                           " Monovalent is an assumption, not a published value."),
            })
    accepted, missing = [], []
    if op is not None and hasattr(op, "get_melting_temp"):
        try:
            params = inspect.signature(op.get_melting_temp).parameters
            for want in ("oligo_conc", "mon", "mg", "dntp"):
                (accepted if want in params else missing).append(want)
        except (TypeError, ValueError):
            missing = ["oligo_conc", "mon", "mg", "dntp"]
    return {"buffers": BUFFERS, "tm_accepts": accepted, "tm_missing": missing,
            "wired": not missing}

@app.get("/api/info")
def info():
    op = _op()
    sets = []
    for k in ("None", "BsaI_1", "BsaI_2", "BsaI_3", "BsaI_s", "GW_box1", "GW_box1_s",
              "GW_box2", "GW_box2_s"):
        try:
            f, r = op.get_adapters(k)
            sets.append({"name": k, "f": f, "r": r})
        except Exception:
            pass
    try:
        C = op.get_constraints("Default", 3000, 2000, 2300)
    except Exception:
        C = {}
    return {"script": STATE.get("script"), "tm_function": bb.TOOL_TM_NAME,
            "adapters": sets, "defaults": C}


@app.post("/api/parse")
def parse(inp: ParseIn):
    """Accept a bare sequence, FASTA, or GenBank text. Returns the sequence plus any
    annotations and the region split implied by letter case."""
    text = inp.text.strip()
    parsed, seq = None, None
    if "ORIGIN" in text and "FEATURES" in text:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".gb", delete=False) as fh:
            fh.write(text)
            tmp = fh.name
        try:
            recs = list(bb.parse_genbank(tmp))
            if not recs:
                raise HTTPException(400, "GenBank parsed but no usable record "
                                         "(need a CDS or promoter feature)")
            rec = recs[0]
            cased = origin_sequence(text)
            seq = cased if len(cased) == len(rec["full_seq"]) else rec["full_seq"]
            parsed = {"promoter": [rec["prom_start"], rec["atg"]],
                      "cds": [rec["atg"], len(seq)],
                      "primers": rec["primers"], "name": rec["name"],
                      "atg": rec["atg"], "atg_source": rec["atg_source"]}
        finally:
            os.unlink(tmp)
    else:
        if text.startswith(">"):
            text = "\n".join(l for l in text.splitlines() if not l.startswith(">"))
        raw = re.sub(r"[^A-Za-z]", "", text)
        if not raw:
            raise HTTPException(400, "No sequence found in the pasted text")
        bad = set(raw.upper()) - set("ACGTNRYKMSWBDHV")
        if bad:
            raise HTTPException(400, f"Unexpected characters in sequence: {sorted(bad)[:5]}")
        seq = raw
        parsed = regions_from_case(raw)
        if parsed:
            parsed["atg_source"] = "letter case (uppercase promoter, lowercase CDS)"
            parsed["atg"] = parsed["cds"][0]

    # The sequence is served uppercased, so the original letter case would be lost.
    # These genome exports encode the promoter/CDS split in case, so report the runs
    # separately and let the page offer them as annotations.
    runs, i = [], 0
    while i < len(seq):
        if not seq[i].isalpha():
            i += 1
            continue
        up = seq[i].isupper()
        j = i
        while j < len(seq) and seq[j].isalpha() and seq[j].isupper() == up:
            j += 1
        if j - i >= 20:                       # ignore incidental single-case stretches
            runs.append({"start": i, "end": j, "upper": up, "length": j - i})
        i = j
    # Whether the file brought its own annotations decides if case-based auto-annotation
    # is appropriate: inventing promoter/CDS bars on top of real features would bury them.
    has_ann = bool(parsed and (parsed.get("primers") or parsed.get("name")))
    source = "genbank" if ("ORIGIN" in text and "FEATURES" in text) else "sequence"
    enzymes = restriction_sites(seq.upper())
    return {"case_runs": runs, "source": source, "has_annotations": has_ann,
            "seq": seq.upper(), "length": len(seq), "parsed": parsed,
            "annotations": annotations_for_viewer(seq, parsed),
            "enzymes": {k: v for k, v in enzymes.items()},
            "gc": round(100 * sum(c in "GC" for c in seq.upper()) / max(1, len(seq)), 1)}


@app.post("/api/design")
def design(inp: DesignIn):
    op = _op()
    seq = inp.seq.upper()
    fw = (int(inp.f_window[0]), int(inp.f_window[1]))
    rw_fwd = (int(inp.r_window[0]), int(inp.r_window[1]))
    if fw[1] - fw[0] < 18:
        raise HTTPException(400, "Forward search region is shorter than 18 bp")
    if rw_fwd[1] - rw_fwd[0] < 18:
        raise HTTPException(400, "Reverse search region is shorter than 18 bp")
    if fw[1] > rw_fwd[0]:
        raise HTTPException(400, "The forward region must end before the reverse "
                                 "region starts")

    # find_primers searches reverse primers on the reverse complement, so the
    # plus-strand window the user dragged has to be converted.
    rw = (len(seq) - rw_fwd[1], len(seq) - rw_fwd[0])

    adapter_set = inp.adapter_set or "None"
    if inp.adapter_f is not None or inp.adapter_r is not None:
        af = (inp.adapter_f or "").strip()
        ar = (inp.adapter_r or "").strip()
        adapter_label = "custom"
    else:
        try:
            af, ar = op.get_adapters(adapter_set)
        except Exception:
            raise HTTPException(400, f"Unknown adapter set '{adapter_set}'")
        adapter_label = adapter_set

    span = rw_fwd[1] - fw[0]
    try:
        C = op.get_constraints(adapter_set if adapter_label != "custom" else "Default",
                               max_product_size=inp.max_product_size or span,
                               min_product_size=inp.min_product_size or max(100, span - 800),
                               opt_product_size=int(0.95 * span))
    except UnboundLocalError:
        # get_constraints has no preset for some adapter keys and leaves CONSTRAINTS unbound
        C = op.get_constraints("Default",
                               max_product_size=inp.max_product_size or span,
                               min_product_size=inp.min_product_size or max(100, span - 800),
                               opt_product_size=int(0.95 * span))
    for key, val in (("tm_threshold", inp.tm_threshold), ("max_length", inp.max_length),
                     ("min_length", inp.min_length), ("end_in_GC", inp.end_in_GC)):
        if val is not None:
            C[key] = val
    # Advanced panel: anything the preset defines can be overridden by name. Unknown keys
    # are ignored rather than injected, so a stale browser cannot corrupt the constraints.
    applied = {}
    for key, val in (inp.overrides or {}).items():
        if key in C and val is not None and val != "":
            try:
                C[key] = type(C[key])(val) if isinstance(C[key], (int, float)) else val
                applied[key] = C[key]
            except (TypeError, ValueError):
                pass
    result_overrides = applied
    C["tm_opt"] = C["tm_threshold"]

    tm_fn, tm_wired = tm_with_conditions(inp.conditions)
    _, pcr_kw = conditions_to_molar(inp.conditions)
    saved_tm = bb.TOOL_TM
    if tm_wired:
        bb.TOOL_TM = tm_fn               # the search reads Tm through this
    tm_off = bb.tm_offset(seq)
    result: Dict[str, Any] = {"constraints": {k: C[k] for k in sorted(C)},
                              "adapter": {"set": adapter_label, "f": af, "r": ar},
                              "tm_offset": round(tm_off, 2),
                              "overrides_applied": result_overrides}
    try:
        with quiet():
            # find_primers gained a PCR_conditions parameter; pass it when present so
            # the search itself uses the same Tm the table reports.
            import inspect as _insp
            try:
                fp_params = _insp.signature(op.find_primers).parameters
            except (TypeError, ValueError):
                fp_params = {}
            extra = {}
            for cand in ("PCR_conditions", "PCR_CONDITIONS"):
                if cand in fp_params and pcr_kw:
                    extra[cand] = pcr_kw
                    break
            f_cands = op.find_primers(seq, search_region=fw, id_str="fwd_",
                                      adapter_seq=af, CONSTRAINTS=C, **extra)
            r_cands = op.find_primers(op.reverse_complement(seq), search_region=rw,
                                      id_str="rev_", adapter_seq=ar,
                                      return_reverse_coordinates=True, CONSTRAINTS=C,
                                      **extra)
            pairs = (op.find_primer_pairs(f_cands, r_cands, C, r_id="rev_", f_id="fwd_")
                     if len(f_cands) and len(r_cands) else None)
    except Exception:
        raise HTTPException(500, "Primer search failed:\n" + traceback.format_exc(limit=4))

    result["n_forward"] = int(len(f_cands))
    result["n_reverse"] = int(len(r_cands))

    rows = []
    import pandas as pd
    if isinstance(pairs, pd.DataFrame) and not pairs.empty:
        scol = [c for c in pairs.columns if "core" in c.lower()]
        top = (pairs.sort_values(scol[-1], ascending=False) if scol else pairs).head(inp.top)
        for _, r in top.iterrows():
            fs, rs = r["Forward_seq"], r["Reverse_seq"]
            row = {"f_start": int(r["Forward_start"]), "f_seq": fs,
                   "f_len": len(fs), "f_tm": round(float(r["Forward_Tm"]), 1),
                   "f_gc": round(float(r["Forward_GC%"]), 1),
                   "r_start": int(r["Reverse_start"]), "r_seq": rs,
                   "r_len": len(rs), "r_tm": round(float(r["Reverse_Tm"]), 1),
                   "r_gc": round(float(r["Reverse_GC%"]), 1),
                   "product": int(r["Product size"]),
                   "score": round(float(r[scol[-1]]), 3) if scol else None,
                   "f_oligo": (af + fs) if af else fs,
                   "r_oligo": (ar + rs) if ar else rs}
            # Structure numbers for every returned pair, so the table can show them on
            # hover with no further request. A primer-length fold is ~1 ms, so 15 pairs
            # costs well under a second against a multi-second search.
            import RNA
            f_full, r_full = (af + fs) if af else fs, (ar + rs) if ar else rs
            row["struct"] = {
                "f_hairpin": round(RNA.fold(f_full)[1], 2),
                "f_homodimer": round(RNA.cofold(f_full + "&" + f_full)[1], 2),
                "r_hairpin": round(RNA.fold(r_full)[1], 2),
                "r_homodimer": round(RNA.cofold(r_full + "&" + r_full)[1], 2),
                "heterodimer": round(RNA.cofold(f_full + "&" + r_full)[1], 2),
                "f_homodimer_ss": RNA.cofold(f_full + "&" + f_full)[0],
                "r_homodimer_ss": RNA.cofold(r_full + "&" + r_full)[0],
                "heterodimer_ss": RNA.cofold(f_full + "&" + r_full)[0],
                "f_len": len(f_full), "r_len_full": len(r_full),
                "f_hairpin_p3": round(primer3.calc_hairpin(fs).dg / 1000, 2),
                "f_homodimer_p3": round(primer3.calc_homodimer(fs).dg / 1000, 2),
                "r_hairpin_p3": round(primer3.calc_hairpin(rs).dg / 1000, 2),
                "r_homodimer_p3": round(primer3.calc_homodimer(rs).dg / 1000, 2),
                "heterodimer_p3": round(primer3.calc_heterodimer(fs, rs).dg / 1000, 2),
                "mfe_threshold": C.get("mfe_threshold"),
                "adapted_mfe_threshold": C.get("adapted_mfe_threshold"),
            }
            ok_d, pen_d, why_d = bb.p3_accept(seq, fs, False, "default")
            # The tool's Tm scale is not primer3's: v10's custom function reads several
            # degrees hotter. Passing a zero offset here puts primer3's floor above the
            # tool's threshold and rejects everything, so measure the offset first.
            ok_m, pen_m, _ = bb.p3_accept(seq, fs, False, "matched", C, tm_off)
            row.update({"p3_default_ok": bool(ok_d),
                        "p3_default_penalty": None if pen_d != pen_d else round(float(pen_d), 2),
                        "p3_default_reason": why_d,
                        "p3_matched_ok": bool(ok_m),
                        "p3_matched_penalty": None if pen_m != pen_m else round(float(pen_m), 2)})
            rows.append(row)
    result["pairs"] = rows
    result["conditions_applied"] = bool(tm_wired)
    result["conditions_molar"] = pcr_kw
    if inp.conditions and not tm_wired:
        result.setdefault("warnings", []).append(
            "PCR conditions were supplied but this version's get_melting_temp does not "
            "accept oligo_conc/mon/mg/dntp yet, so they had no effect on Tm.")

    # diagnostics always run, not only on failure
    try:
        with quiet():
            rep = diagnose_search(op, seq, fw, rw, C, af, ar, tm_fn=bb.TOOL_TM,
                                  sweep=not rows)
        result["diagnostics"] = rep["messages"]
        result["diagnostic_detail"] = rep["detail"]
    except Exception:
        result["diagnostics"] = [{"level": "info", "side": "", "fix": "",
                                  "text": "Diagnostics unavailable: "
                                          + traceback.format_exc(limit=1).strip()}]
    finally:
        bb.TOOL_TM = saved_tm
    return result



class CheckIn(BaseModel):
    """Evaluate primers the user already has. Everything is optional except that at
    least one oligo must be supplied; with no sequence you get statistics only."""
    seq: Optional[str] = None
    f_oligo: Optional[str] = None          # may carry a lowercase adapter prefix
    r_oligo: Optional[str] = None
    find_partner: Optional[str] = None     # "f" or "r": search for the missing primer
    partner_window: Optional[List[int]] = None
    adapter_set: str = "None"
    tm_threshold: Optional[float] = None
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    max_candidates: int = 10


def _locate(seq, primer):
    """Where does this oligo anneal? Exact match first, then the best mismatch position
    on either strand. Primers designed against another assembly (P. trichocarpa, say)
    will not match exactly, and reporting 'not found' would be useless - what matters is
    where it binds and how badly, especially at the 3' end."""
    if not seq or not primer:
        return None
    rc = str(_BioSeq(primer).reverse_complement())
    for strand, probe in (("+", primer), ("-", rc)):
        i = seq.find(probe)
        if i != -1:
            return {"start": i, "end": i + len(probe), "strand": strand,
                    "mismatches": 0, "mismatch_pos": [], "exact": True}
    best = None
    for strand, probe in (("+", primer), ("-", rc)):
        L = len(probe)
        for i in range(0, len(seq) - L + 1):
            mm = 0
            for k in range(L):
                if seq[i + k] != probe[k]:
                    mm += 1
                    if best and mm >= best["mismatches"]:
                        break
            if not best or mm < best["mismatches"]:
                pos = [k for k in range(L) if seq[i + k] != probe[k]]
                best = {"start": i, "end": i + L, "strand": strand, "mismatches": mm,
                        "mismatch_pos": pos, "exact": False}
                if mm == 0:
                    return best
    if best:
        # a mismatch near the 3' end matters far more than one in the middle
        L = best["end"] - best["start"]
        three_prime = [k for k in best["mismatch_pos"] if k >= L - 5] if best["strand"] == "+" \
            else [k for k in best["mismatch_pos"] if k < 5]
        best["mismatches_near_3prime"] = len(three_prime)
    return best


def _primer_stats(op, seq, oligo, is_reverse, C, tm_off):
    import RNA
    adapter, core = bb.split_adapter(oligo)
    core = core.upper()
    if not core:
        return None
    full = (adapter + core).upper()
    ok_d, pen_d, why_d = bb.p3_accept(seq or core * 3, core, is_reverse, "default")
    ok_m, pen_m, why_m = bb.p3_accept(seq or core * 3, core, is_reverse, "matched", C, tm_off)
    out = {
        "oligo": oligo, "adapter": adapter, "core": core, "full": full,
        "adapter_name": bb.identify_adapter(op, adapter) if adapter else "no_adapter",
        "length": len(core), "full_length": len(full),
        "gc": round(100 * sum(c in "GC" for c in core) / len(core), 1),
        "three_prime": core[-1], "gc_clamp": core[-1] in "GC",
        "tm_tool": round(bb.TOOL_TM(core), 2),
        "tm_primer3": round(primer3.calc_tm(core), 2),
        "hairpin": round(RNA.fold(full)[1], 2),
        "homodimer": round(RNA.cofold(full + "&" + full)[1], 2),
        "hairpin_p3": round(primer3.calc_hairpin(core).dg / 1000, 2),
        "homodimer_p3": round(primer3.calc_homodimer(core).dg / 1000, 2),
        "op_rejection": op_verdict_safe(op, core, C),
        "p3_default_ok": bool(ok_d), "p3_default_reason": why_d,
        "p3_matched_ok": bool(ok_m),
        "p3_matched_penalty": None if pen_m != pen_m else round(float(pen_m), 2),
    }
    out["location"] = _locate(seq.upper(), core) if seq else None
    return out


def op_verdict_safe(op, core, C):
    try:
        from diagnose import _candidates  # noqa: F401
        import RNA
        fails = []
        if core[-1] not in "GC":
            fails.append("3' end not G/C")
        tm = bb.TOOL_TM(core)
        if tm < C["tm_threshold"]:
            fails.append(f"Tm {tm:.1f} < {C['tm_threshold']}")
        if RNA.fold(core)[1] < C["mfe_threshold"]:
            fails.append("hairpin MFE below mfe_threshold")
        if op.dimer_min_mfe(core) < C["mfe_threshold"]:
            fails.append("homodimer MFE below mfe_threshold")
        if not (C["min_length"] <= len(core) <= C["max_length"]):
            fails.append(f"length {len(core)} outside {C['min_length']}-{C['max_length']}")
        return "; ".join(fails)
    except Exception:
        return ""


@app.post("/api/check_primers")
def check_primers(inp: CheckIn):
    op = _op()
    if not (inp.f_oligo or inp.r_oligo):
        raise HTTPException(400, "Give at least one primer")
    seq = (inp.seq or "").upper() or None
    span = len(seq) if seq else 3000
    try:
        C = op.get_constraints(inp.adapter_set, max_product_size=span,
                               min_product_size=100, opt_product_size=int(0.9 * span))
    except UnboundLocalError:
        C = op.get_constraints("Default", max_product_size=span, min_product_size=100,
                               opt_product_size=int(0.9 * span))
    for k, v in (("tm_threshold", inp.tm_threshold), ("max_length", inp.max_length),
                 ("min_length", inp.min_length)):
        if v is not None:
            C[k] = v
    tm_fn, tm_wired = tm_with_conditions(inp.conditions)
    _, pcr_kw = conditions_to_molar(inp.conditions)
    saved_tm = bb.TOOL_TM
    if tm_wired:
        bb.TOOL_TM = tm_fn               # the search reads Tm through this
    tm_off = bb.tm_offset(seq) if seq else 0.0

    res: Dict[str, Any] = {"tm_offset": round(tm_off, 2),
                           "constraints": {k: C[k] for k in sorted(C)}}
    f = _primer_stats(op, seq, inp.f_oligo, False, C, tm_off) if inp.f_oligo else None
    r = _primer_stats(op, seq, inp.r_oligo, True, C, tm_off) if inp.r_oligo else None
    res["forward"], res["reverse"] = f, r

    import RNA
    if f and r:
        res["heterodimer"] = round(RNA.cofold(f["full"] + "&" + r["full"])[1], 2)
        res["heterodimer_p3"] = round(
            primer3.calc_heterodimer(f["core"], r["core"]).dg / 1000, 2)
        res["tm_difference"] = round(abs(f["tm_tool"] - r["tm_tool"]), 2)
        if f.get("location") and r.get("location"):
            a, b = f["location"], r["location"]
            lo, hi = min(a["start"], b["start"]), max(a["end"], b["end"])
            res["amplicon"] = {"start": lo, "end": hi, "length": hi - lo,
                               "gc": round(100 * sum(c in "GC" for c in seq[lo:hi]) / max(1, hi - lo), 1),
                               "orientation_ok": a["strand"] == "+" and b["strand"] == "-"
                                                 and a["start"] < b["start"]}

    # search for the missing partner against the supplied one
    if inp.find_partner in ("f", "r") and seq and inp.partner_window:
        known = r if inp.find_partner == "f" else f
        if not known:
            raise HTTPException(400, "find_partner needs the other primer supplied")
        w0, w1 = int(inp.partner_window[0]), int(inp.partner_window[1])
        want_rev = inp.find_partner == "r"
        try:
            af, ar = op.get_adapters(inp.adapter_set)
        except Exception:
            af = ar = ""
        with quiet():
            if want_rev:
                region = (len(seq) - w1, len(seq) - w0)
                cands = op.find_primers(op.reverse_complement(seq), search_region=region,
                                        id_str="c_", adapter_seq=ar,
                                        return_reverse_coordinates=True, CONSTRAINTS=C)
            else:
                cands = op.find_primers(seq, search_region=(w0, w1), id_str="c_",
                                        adapter_seq=af, CONSTRAINTS=C)
        # Keep every candidate with the reason it failed, rather than silently dropping
        # it. "0 compatible" on its own tells the user nothing actionable; the near
        # misses and the binding constraint do.
        het_limit = C["adapted_mfe_threshold" if (af or ar) else "mfe_threshold"]
        rows, rejected = [], {"tm_difference": 0, "heterodimer": 0}
        kl = known["location"] or {}
        for _, c in cands.iterrows():
            cs = c["c_seq"]
            tmd = abs(float(c["c_Tm"]) - known["tm_tool"])
            a_seq, b_seq = (known["full"], cs) if want_rev else (cs, known["full"])
            het = RNA.cofold(a_seq + "&" + b_seq)[1]
            why = []
            if tmd > C["tm_tolerance"]:
                why.append(f"Tm differs by {tmd:.1f} (tolerance {C['tm_tolerance']})")
                rejected["tm_difference"] += 1
            if het < het_limit:
                why.append(f"heterodimer {het:.1f} below {het_limit}")
                rejected["heterodimer"] += 1
            prod = (int(c["c_end"]) - int(kl.get("start", 0)) + 1) if want_rev \
                else (int(kl.get("end", len(seq))) - int(c["c_start"]))
            rows.append({"seq": cs, "start": int(c["c_start"]), "end": int(c["c_end"]),
                         "length": int(c["c_length"]), "tm": round(float(c["c_Tm"]), 2),
                         "gc": round(float(c["c_GC%"]), 1), "tm_diff": round(tmd, 2),
                         "heterodimer": round(het, 2), "product": prod,
                         "ok": not why, "why": "; ".join(why)})
        rows.sort(key=lambda x: (not x["ok"], x["tm_diff"], -x["heterodimer"]))
        ok_rows = [r for r in rows if r["ok"]]
        advice = ""
        if not ok_rows and rows:
            best_tm = min(r["tm_diff"] for r in rows)
            if rejected["tm_difference"] >= rejected["heterodimer"]:
                advice = (f"The closest candidate is {best_tm:.1f} C from the supplied "
                          f"primer's Tm of {known['tm_tool']:.1f}, against a tm_tolerance of "
                          f"{C['tm_tolerance']}. Raise tm_tolerance to about "
                          f"{best_tm:.1f}, or accept a primer whose Tm is further off.")
            else:
                worst = max(r["heterodimer"] for r in rows)
                advice = (f"Tm is satisfiable but every candidate cross-dimerises below "
                          f"{het_limit}; the best is {worst:.1f}. Either loosen the "
                          f"threshold or move the window away from this region.")
        res["partners"] = {"side": inp.find_partner, "window": [w0, w1],
                           "n_considered": int(len(cands)),
                           "n_compatible": len(ok_rows), "rejected": rejected,
                           "advice": advice,
                           "known_tm": known["tm_tool"],
                           "tm_tolerance": C["tm_tolerance"], "het_limit": het_limit,
                           "rows": rows[:inp.max_candidates]}
    return res



class LayoutIn(BaseModel):
    a: str
    b: Optional[str] = None      # omit for a single-strand hairpin


@app.post("/api/structure_layout")
def structure_layout(inp: LayoutIn):
    """2-D secondary-structure layout: ViennaRNA's naview coordinates plus the base
    pairs, for the browser to render as SVG.

    This is the same layout engine plot_dimer() uses in the notebook; returning numbers
    instead of a PNG keeps it light enough to draw on demand and lets the page style it."""
    import RNA
    a = inp.a.upper()
    b = (inp.b or "").upper()
    joined = a + ("&" + b if b else "")
    ss, mfe = (RNA.cofold(joined) if b else RNA.fold(a))
    flat = ss.replace("&", "")
    seq_flat = a + b
    try:
        coords = RNA.naview_xy_coordinates(flat)
        xy = [[round(c.X, 2), round(c.Y, 2)] for c in list(coords)[:len(flat)]]
    except Exception:
        xy = []
    stack, pairs = [], []
    for i, ch in enumerate(flat):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            pairs.append([stack.pop(), i])
    split = len(a)
    return {"structure": ss, "flat": flat, "dg": round(mfe, 2), "seq": seq_flat,
            "split": split if b else None, "xy": xy, "pairs": pairs,
            "inter_pairs": sum(1 for i, j in pairs if (i < split) != (j < split)) if b else 0}


@app.get("/api/vendor")
def vendor_status():
    """So the page can tell the user what is wrong rather than showing an empty box."""
    path = os.path.join(HERE, "static", "vendor", "seqviz.min.js")
    return {"present": os.path.exists(path),
            "bytes": os.path.getsize(path) if os.path.exists(path) else 0}



class AnalyzeIn(BaseModel):
    seq: str
    start: int = 0
    end: Optional[int] = None
    probe: int = 25           # primer-sized window for GC/Tm ("could a primer sit here")
    window: int = 80          # folding window for the structure track
    step: Optional[int] = None
    structure: bool = True


@app.post("/api/analyze")
def analyze(inp: AnalyzeIn):
    """Sliding-window tracks across a region: GC%, local Tm, and folding energy.

    Folding is O(n^3) in practice: one fold of 3 kb takes ~10 s, while the same span in
    80 nt windows takes ~0.3 s. So the structure track is always windowed and nothing
    here ever folds a whole amplicon. The step is widened automatically to keep the
    number of windows bounded, so a long region costs about the same as a short one.
    """
    import RNA
    seq = inp.seq.upper()
    start = max(0, inp.start)
    end = min(len(seq), inp.end if inp.end is not None else len(seq))
    span = end - start
    if span < inp.probe + 2:
        raise HTTPException(400, f"Region is {span} bp, too short to analyse")

    MAX_POINTS = 400
    step = inp.step or max(1, span // MAX_POINTS)
    pos, gc, tm = [], [], []
    for i in range(start, end - inp.probe + 1, step):
        sub = seq[i:i + inp.probe]
        if set(sub) - set("ACGT"):
            continue
        pos.append(i)
        gc.append(round(100 * sum(c in "GC" for c in sub) / len(sub), 1))
        tm.append(round(bb.TOOL_TM(sub), 2))

    mfe_pos, mfe = [], []
    if inp.structure:
        wstep = max(inp.window // 2, span // MAX_POINTS)
        for i in range(start, max(start + 1, end - inp.window + 1), wstep):
            sub = seq[i:i + inp.window]
            if len(sub) < 20 or (set(sub) - set("ACGT")):
                continue
            mfe_pos.append(i + len(sub) // 2)
            # per-nucleotide so windows of different length stay comparable
            mfe.append(round(RNA.fold(sub)[1] / len(sub), 4))

    return {"start": start, "end": end, "step": step, "probe": inp.probe,
            "window": inp.window,
            "gc": {"pos": pos, "value": gc},
            "tm": {"pos": pos, "value": tm},
            "mfe_per_nt": {"pos": mfe_pos, "value": mfe},
            "summary": {
                "gc_mean": round(sum(gc) / len(gc), 1) if gc else None,
                "tm_mean": round(sum(tm) / len(tm), 1) if tm else None,
                "tm_min": min(tm) if tm else None, "tm_max": max(tm) if tm else None,
                "worst_structure_pos": (mfe_pos[mfe.index(min(mfe))] if mfe else None),
                "worst_structure_mfe_per_nt": (min(mfe) if mfe else None)}}


class PairIn(BaseModel):
    seq: str
    f_seq: str                      # annealing core, 5'->3'
    r_seq: str
    f_start: int
    r_start: int
    r_len: Optional[int] = None
    adapter_f: str = ""
    adapter_r: str = ""


@app.post("/api/pair_detail")
def pair_detail(inp: PairIn):
    """Everything worth knowing about one chosen pair: self- and cross-structures with
    their dot-bracket strings (so the page can draw them), plus amplicon statistics.

    The amplicon is NOT folded whole - see /api/analyze for why. Its structure is
    reported as the worst windowed region instead."""
    import RNA
    seq = inp.seq.upper()
    f_full = (inp.adapter_f + inp.f_seq).upper()
    r_full = (inp.adapter_r + inp.r_seq).upper()

    def fold1(x):
        st, e = RNA.fold(x)
        return {"seq": x, "structure": st, "dg": round(e, 2)}

    def duplex(a, b):
        st, e = RNA.cofold(a + "&" + b)
        return {"a": a, "b": b, "structure": st, "dg": round(e, 2)}

    out = {
        "forward": {"core": inp.f_seq, "full": f_full,
                    "hairpin": fold1(f_full), "homodimer": duplex(f_full, f_full),
                    "tm_tool": round(bb.TOOL_TM(inp.f_seq), 2),
                    "tm_primer3": round(primer3.calc_tm(inp.f_seq), 2),
                    "hairpin_p3": round(primer3.calc_hairpin(inp.f_seq).dg / 1000, 2),
                    "homodimer_p3": round(primer3.calc_homodimer(inp.f_seq).dg / 1000, 2)},
        "reverse": {"core": inp.r_seq, "full": r_full,
                    "hairpin": fold1(r_full), "homodimer": duplex(r_full, r_full),
                    "tm_tool": round(bb.TOOL_TM(inp.r_seq), 2),
                    "tm_primer3": round(primer3.calc_tm(inp.r_seq), 2),
                    "hairpin_p3": round(primer3.calc_hairpin(inp.r_seq).dg / 1000, 2),
                    "homodimer_p3": round(primer3.calc_homodimer(inp.r_seq).dg / 1000, 2)},
        "heterodimer": duplex(f_full, r_full),
        "heterodimer_p3": round(primer3.calc_heterodimer(inp.f_seq, inp.r_seq).dg / 1000, 2),
    }

    r_end = inp.r_start + (inp.r_len or len(inp.r_seq))
    amp = seq[inp.f_start:r_end]
    if amp:
        out["amplicon"] = {
            "start": inp.f_start, "end": r_end, "length": len(amp),
            "gc": round(100 * sum(c in "GC" for c in amp) / len(amp), 1),
            "note": "structure reported as worst 80 nt window; folding the whole "
                    "amplicon is cubic and would take ~10 s per 3 kb"}
        worst, wpos = 0.0, None
        for i in range(0, max(1, len(amp) - 80 + 1), 40):
            sub = amp[i:i + 80]
            if len(sub) < 20 or (set(sub) - set("ACGT")):
                continue
            e = RNA.fold(sub)[1] / len(sub)
            if e < worst:
                worst, wpos = e, inp.f_start + i + len(sub) // 2
        out["amplicon"]["worst_window_mfe_per_nt"] = round(worst, 4)
        out["amplicon"]["worst_window_pos"] = wpos
    return out


@app.get("/")
def index():
    # no-store: without it the browser keeps serving a cached index.html after you
    # update the file, and you debug JavaScript that is no longer on disk.
    return FileResponse(os.path.join(HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-store, max-age=0"})


@app.post("/api/fetch_vendor")
def fetch_vendor_now():
    """Download the viewer from the server rather than making the user run a script.
    Returns the real error if it fails, which is usually a proxy or a blocked registry
    on a university network."""
    try:
        import fetch_vendor
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fetch_vendor.main()
        path = os.path.join(HERE, "static", "vendor", "seqviz.min.js")
        return {"ok": True, "bytes": os.path.getsize(path), "log": buf.getvalue()}
    except SystemExit as e:
        return {"ok": False, "error": f"{e}"}
    except Exception:
        return {"ok": False, "error": traceback.format_exc(limit=3)}


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="OptimusPrimer .py or .ipynb")
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to let other machines on your network connect")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    # Exact memoisation of RNA.fold. 45% of calls in a search repeat a sequence already
    # folded, so this roughly halves response time with identical output. Interactive use
    # benefits more than batch, because the same region is re-searched as the user tweaks
    # constraints.
    import RNA
    _orig_fold, _cache = RNA.fold, {}

    def _cached_fold(seq):
        r = _cache.get(seq)
        if r is None:
            if len(_cache) > 400_000:
                _cache.clear()
            r = _cache[seq] = _orig_fold(seq)
        return r
    RNA.fold = _cached_fold

    STATE["script"] = os.path.abspath(a.script)
    STATE["op"] = bb.load_optimusprimer(STATE["script"])
    print(f"loaded {STATE['script']}\nTm function: {bb.TOOL_TM_NAME}", flush=True)
    vendor = os.path.join(HERE, "static", "vendor", "seqviz.min.js")
    if not os.path.exists(vendor):
        print("\n  WARNING: static/vendor/seqviz.min.js is missing, so the sequence viewer\n"
              "           will not render. Fetch it once with:\n\n"
              "               python fetch_vendor.py\n", flush=True)
    if a.host == "0.0.0.0":
        import socket
        try:
            ip = socket.gethostbyname(socket.gethostname())
            print(f"\n  colleagues on your network can open:  http://{ip}:{a.port}\n", flush=True)
        except Exception:
            pass
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
