"""Reproduced figures PDF manifest, `figures.toml` panel inventory, and L1 output checks.

`runpapers` itself stays zero-dependency (stdlib only); `build_pdf()` serializes a deterministic JSON manifest and
invokes the PEP 723 script `_pdf_builder.py` via `uv run --script`.
"""
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import __version__, data, recipes, verify
from .registry import FIGURES_FILE, read_json, sha256_file

ALLOWED_TOP_KEYS = {"titles", "figure", "not_reproduced"}
ALLOWED_FIGURE_KEYS = {"number", "title", "published", "published_data"}
ALLOWED_NOT_REPRO_KEYS = {"panels", "reason", "figure"}
FIGURE_EXTS_ORDER = (".pdf", ".svg", ".png", ".jpg", ".jpeg")

_FIG_ID_RX = re.compile(r"^([Ss])?([1-9]\d*)$")
_FIG_PREF_RX = r"(?:(?:(supp(?:l(?:ement(?:al|ary)?)?)?\.?)\s+)?(fig(?:ure)?s?\.?)\s*)?"
_UNLETTERED_FIG_RX = re.compile(rf"^\s*{_FIG_PREF_RX}([Ss]?[1-9]\d*)\s*$", re.I)
_PANEL_RANGE_CHUNK_RX = re.compile(
    rf"^(?:{_FIG_PREF_RX}([Ss]?[1-9]\d*))?(\s*)([A-Za-z])\s*[-–]\s*(?:{_FIG_PREF_RX}([Ss]?[1-9]\d*)\s*)?([A-Za-z])$",
    re.I,
)
_PANEL_ATOM_CHUNK_RX = re.compile(
    rf"^(?:{_FIG_PREF_RX}([Ss]?[1-9]\d*))?(\s*)([A-Za-z]{{1,8}})$",
    re.I,
)
_QUAL_RECIPE_PREF_RX = re.compile(
    r"(?:^|\b)(?:(?P<supp>supp(?:l(?:ement(?:al|ary)?)?)?\.?)\s+)?(?P<fig>fig(?:ure)?s?\.?)\s*"
    r"(?P<num>[Ss]?[1-9]\d*)(?P<ch>[A-Za-z])?(?![A-Za-z0-9])"
    r"|(?:^|\b)(?P<snum>[Ss][1-9]\d*)(?P<sch>[A-Za-z])?(?![A-Za-z0-9])",
    re.I,
)
_LEADING_MAIN_QUAL_RX = re.compile(r"^\s*([1-9]\d*)([A-Za-z])(?![A-Za-z0-9])")
_FALLBACK_RID_RX = re.compile(r"^(?:(s(?:upp)?)[_-]?)?fig(?:ure)?[_-]?(s?[1-9]\d*)([a-z]*)$", re.I)
_WHOLE_TOKEN_RX = re.compile(
    rf"^(?:{_FIG_PREF_RX}([Ss]?[1-9]\d*))?\s*([A-Za-z])(?:\s*[-–]\s*(?:{_FIG_PREF_RX}([Ss]?[1-9]\d*)\s*)?([A-Za-z]))?$",
    re.I,
)
_EMBEDDED_PANEL_RX = re.compile(
    r"\b(?:(?:(?P<supp>supp(?:l(?:ement(?:al|ary)?)?)?\.?)\s+)?(?P<fig>fig(?:ure)?s?\.?)\s*)?"
    r"(?P<num>[Ss]?[1-9]\d?)(?P<ch>[A-Z])\b",
    re.I,
)
_EMBEDDED_FIG_RX = re.compile(
    r"\b(?:(?:(?P<supp>supp(?:l(?:ement(?:al|ary)?)?)?\.?)\s+)?(?P<fig>fig(?:ure)?s?\.?)\s*(?P<num>[Ss]?[1-9]\d?)(?![A-Za-z0-9])"
    r"(?P<coord>(?:\s*(?:,|\band\b)\s*[Ss]?[1-9]\d?(?![A-Za-z0-9]))*)"
    r"|(?P<snum>[Ss][1-9]\d?)(?![A-Za-z0-9]))",
    re.I,
)
_COORD_CONNECTOR_RX = re.compile(
    r"^(?:\([A-Za-z0-9ivxIVX,\s–-]+\))?\s*(?:,|\band\b|\bor\b|&|/|-|–)\s*$",
    re.I,
)


def normalize_figure_id(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 1 else None
    if isinstance(val, str):
        m = _FIG_ID_RX.match(val.strip())
        if m:
            n = int(m.group(2))
            return f"S{n}" if m.group(1) else n
    return None


def is_supp_figure(fig_id):
    return isinstance(fig_id, str) and len(fig_id) >= 2 and fig_id[0] in ("S", "s") and fig_id[1:].isdigit()


def figure_number_int(fig_id):
    fid = normalize_figure_id(fig_id)
    if isinstance(fid, int):
        return False, fid
    if isinstance(fid, str) and fid.startswith("S"):
        return True, int(fid[1:])
    return None, 0


def figure_sort_key(fig_id):
    fid = normalize_figure_id(fig_id)
    if isinstance(fid, int):
        return (0, fid, "")
    if isinstance(fid, str):
        return (1, int(fid[1:]), "")
    return (2, 0, str(fig_id))


def _prefixed_fig_id(supp_tok, fig_tok):
    fid = normalize_figure_id(fig_tok)
    if fid is None:
        return None
    return f"S{fid}" if (supp_tok and isinstance(fid, int)) else fid


def is_open_figure_license(license_str):
    raw = str(license_str or "").strip().upper()
    if not raw:
        return False
    norm = re.sub(r"[\s_]+", "-", raw)
    if re.search(r"(?:^|-)N[CD](?:$|-)|(?:^|-)SA(?:$|-)", norm):
        return False
    if norm == "PUBLIC-DOMAIN":
        return True
    return bool(re.fullmatch(r"CC-BY(?:-\d+(?:\.\d+)?)?|CC0(?:-\d+(?:\.\d+)?)?", norm))


def _expand_letter_span(start_ch, end_ch):
    a, b = start_ch.upper(), end_ch.upper()
    if len(a) == 1 and len(b) == 1 and "A" <= a <= "Z" and "A" <= b <= "Z" and ord(a) <= ord(b):
        return [chr(c) for c in range(ord(a), ord(b) + 1)]
    return [a, b]


def _parse_structured_recipe_panel(panel_str):
    raw = str(panel_str or "").strip()
    if not raw:
        return None
    mu = _UNLETTERED_FIG_RX.match(raw)
    if mu:
        return {"figure": _prefixed_fig_id(mu.group(1), mu.group(3)), "letters": [], "label": ""}

    chunks = [c.strip() for c in re.split(r"\s*(?:,|\band\b)\s*", raw, flags=re.I)]
    if not chunks or not all(chunks):
        return None

    fig_num = None
    supp_carry = False
    letters = []
    label_parts = []
    for ch_tok in chunks:
        if "-" in ch_tok or "–" in ch_tok:
            mr = _PANEL_RANGE_CHUNK_RX.match(ch_tok)
            if not mr:
                return None
            if mr.group(1):
                supp_carry = True
            elif mr.group(2):
                supp_carry = False
            f1 = _prefixed_fig_id(mr.group(1) or (supp_carry and not mr.group(2)), mr.group(3)) if mr.group(3) else fig_num
            if f1 is None or (fig_num is not None and f1 != fig_num):
                return None
            if mr.group(6):
                supp_carry = True
            elif mr.group(7):
                supp_carry = False
            f2 = _prefixed_fig_id(mr.group(6) or (supp_carry and not mr.group(7)), mr.group(8)) if mr.group(8) else f1
            if f2 != f1:
                return None
            c1, c2 = mr.group(5).upper(), mr.group(9).upper()
            if ord(c1) > ord(c2):
                return None
            fig_num = f1
            for letter in _expand_letter_span(c1, c2):
                if letter not in letters:
                    letters.append(letter)
            label_parts.append(f"{c1}-{c2}")
        else:
            ma = _PANEL_ATOM_CHUNK_RX.match(ch_tok)
            if not ma:
                return None
            if ma.group(1):
                supp_carry = True
            elif ma.group(2):
                supp_carry = False
            f1 = _prefixed_fig_id(ma.group(1) or (supp_carry and not ma.group(2)), ma.group(3)) if ma.group(3) else fig_num
            if f1 is None or (fig_num is not None and f1 != fig_num):
                return None
            has_fig = bool(ma.group(3))
            has_space = bool(ma.group(4))
            alpha_raw = ma.group(5)
            u = alpha_raw.upper()
            if len(u) >= 2:
                is_consec = all(ord(u[i + 1]) - ord(u[i]) == 1 for i in range(len(u) - 1))
                if not ((has_fig and not has_space) or alpha_raw == u or is_consec):
                    return None
                part_lbl = f"{u[0]}-{u[-1]}" if is_consec else ", ".join(list(u))
            else:
                part_lbl = u
            fig_num = f1
            for letter in u:
                if letter not in letters:
                    letters.append(letter)
            label_parts.append(part_lbl)

    if fig_num is None:
        return None
    return {"figure": fig_num, "letters": letters, "label": ", ".join(label_parts)}


def parse_recipe_panel(panel_str, fallback_id="", index=0):
    raw = str(panel_str or "").strip()
    parsed = _parse_structured_recipe_panel(raw)
    fig_num = parsed["figure"] if parsed is not None else None
    letters = list(parsed["letters"]) if parsed is not None else []
    label = parsed["label"] if parsed is not None else ""
    explicit_unlettered = bool(parsed is not None and not letters and raw)
    rid_fig_only = False

    if fig_num is None or (not letters and not explicit_unlettered and fallback_id):
        mf = _FALLBACK_RID_RX.match(str(fallback_id or "").strip())
        if mf:
            if fig_num is None:
                fig_num = _prefixed_fig_id(mf.group(1), mf.group(2))
                rid_fig_only = fig_num is not None
            tail = (mf.group(3) or "").upper()
            if not letters and tail:
                is_consec = len(tail) >= 2 and all(ord(tail[i + 1]) - ord(tail[i]) == 1 for i in range(len(tail) - 1))
                letters = list(tail)
                label = tail if len(tail) == 1 else (f"{tail[0]}-{tail[-1]}" if is_consec else ", ".join(list(tail)))
            elif not letters and not raw:
                explicit_unlettered = True

    if parsed is None and raw and (fig_num is None or rid_fig_only or (not letters and not explicit_unlettered)):
        mq = _QUAL_RECIPE_PREF_RX.search(raw)
        if mq:
            if mq.group("num"):
                q_fig = _prefixed_fig_id(mq.group("supp"), mq.group("num"))
                q_ch = (mq.group("ch") or "").upper()
            else:
                q_fig = normalize_figure_id(mq.group("snum"))
                q_ch = (mq.group("sch") or "").upper()
            if q_fig is not None and (fig_num is None or (rid_fig_only and is_supp_figure(q_fig))):
                fig_num = q_fig
            if q_ch and not letters and not explicit_unlettered:
                letters = [q_ch]
                label = q_ch
        elif fig_num is None or (not letters and not explicit_unlettered):
            mm = _LEADING_MAIN_QUAL_RX.match(raw)
            if mm:
                if fig_num is None:
                    fig_num = int(mm.group(1))
                if not letters and not explicit_unlettered:
                    q_ch = mm.group(2).upper()
                    letters = [q_ch]
                    label = q_ch

    if fig_num is None:
        probe = raw or str(fallback_id or "")
        ms = re.search(r"(?:^|(?<![A-Za-z])|fig(?:ure)?[_-]?)([Ss][1-9]\d*)", probe, re.I)
        if ms:
            fig_num = normalize_figure_id(ms.group(1))
        else:
            nums = re.findall(r"[1-9]\d*", probe)
            fig_num = int(nums[0]) if nums else 1

    clean_letters = []
    for ch in letters:
        if ch and ch not in clean_letters:
            clean_letters.append(ch)

    if clean_letters:
        ords = [ord(c[0]) for c in clean_letters if c]
        sort_key = (min(ords), max(ords), index)
    else:
        sort_key = (0, 0, index)

    return {
        "figure": fig_num,
        "label": label,
        "letters": clean_letters,
        "unlettered_whole": explicit_unlettered and not clean_letters,
        "panel_display": f"Figure {fig_num}{label}" if label else f"Figure {fig_num}",
        "sort_key": sort_key,
    }


def sort_recipes(recipes):
    return sorted(
        ((parse_recipe_panel(r.get("panel"), fallback_id=r.get("id", ""), index=i), r) for i, r in enumerate(recipes or ())),
        key=lambda pair: (figure_sort_key(pair[0]["figure"]), pair[0]["sort_key"]),
    )


def classify_not_reproduced_panels(panels_str, explicit_fig=None):
    raw = " ".join(str(panels_str or "").split()).strip()
    if not raw:
        return {"ok": False, "error": "panels must be a non-empty string", "is_qualified": False, "figures": [], "whole_panels": []}

    exp_norm = normalize_figure_id(explicit_fig)
    chunks = [c.strip() for c in re.split(r",|\band\b", raw, flags=re.I)]
    if all(chunks):
        whole = []
        cur_fig = exp_norm
        supp_carry = False
        all_matched = True
        fig_conflict = False
        span_conflict = None
        for ch_tok in chunks:
            mt = _WHOLE_TOKEN_RX.match(ch_tok)
            if mt:
                if mt.group(1):
                    supp_carry = True
                elif mt.group(2):
                    supp_carry = False
                tok_fig = _prefixed_fig_id(mt.group(1) or (supp_carry and not mt.group(2)), mt.group(3)) if mt.group(3) else cur_fig
                if tok_fig is None:
                    all_matched = False
                    break
                if mt.group(5):
                    supp_carry = True
                elif mt.group(6):
                    supp_carry = False
                end_fig = _prefixed_fig_id(mt.group(5) or (supp_carry and not mt.group(6)), mt.group(7)) if mt.group(7) else None
                if end_fig is not None and end_fig != tok_fig:
                    span_conflict = (tok_fig, end_fig)
                    break
                if exp_norm is not None and tok_fig != exp_norm:
                    fig_conflict = True
                    break
                cur_fig = tok_fig
                c1 = mt.group(4).upper()
                c2 = mt.group(8).upper() if mt.group(8) else None
                span = _expand_letter_span(c1, c2) if c2 else [c1]
                for letter in span:
                    if (tok_fig, letter) not in whole:
                        whole.append((tok_fig, letter))
                continue
            mu = _UNLETTERED_FIG_RX.match(ch_tok)
            if mu:
                if mu.group(1):
                    supp_carry = True
                elif mu.group(2):
                    supp_carry = False
                tok_fig = _prefixed_fig_id(mu.group(1) or (supp_carry and not mu.group(2)), mu.group(3))
                if tok_fig is None:
                    all_matched = False
                    break
                if exp_norm is not None and tok_fig != exp_norm:
                    fig_conflict = True
                    break
                cur_fig = tok_fig
                if (tok_fig, "") not in whole:
                    whole.append((tok_fig, ""))
                continue
            all_matched = False
            break
        if span_conflict is not None:
            return {
                "ok": False,
                "error": f"panels {raw!r} spans Figure {span_conflict[0]} to Figure {span_conflict[1]}; list each figure separately",
                "is_qualified": False,
                "figures": [],
                "whole_panels": [],
            }
        if fig_conflict:
            return {
                "ok": False,
                "error": f"panels {raw!r} conflicts with figure = {exp_norm}",
                "is_qualified": False,
                "figures": [],
                "whole_panels": [],
            }
        if all_matched and whole:
            figs = sorted({f for f, _ in whole}, key=figure_sort_key)
            return {
                "ok": True,
                "error": None,
                "is_qualified": False,
                "figures": figs,
                "whole_panels": whole,
            }

    panel_candidates = []
    supp_carry = False
    fig_carry = False
    prev_end = None
    for m in _EMBEDDED_PANEL_RX.finditer(raw):
        ch = m.group("ch")
        if not ch.isupper():
            continue
        raw_num = m.group("num")
        has_fig = bool(m.group("fig"))
        has_supp = bool(m.group("supp"))
        is_coord = prev_end is not None and bool(_COORD_CONNECTOR_RX.match(raw[prev_end:m.start()]))
        eff_fig = has_fig or (fig_carry and is_coord)
        has_sub_paren = raw[m.end():].startswith("(")
        is_s_num = raw_num.upper().startswith("S")
        if not eff_fig and not is_s_num and not has_sub_paren and ch == "X":
            continue
        if has_supp:
            supp_carry = True
            fig_carry = True
        elif has_fig:
            supp_carry = False
            fig_carry = True
        elif not is_coord:
            supp_carry = False
            fig_carry = False
        if is_coord and panel_candidates and panel_candidates[-1][2] == prev_end:
            panel_candidates[-1] = (panel_candidates[-1][0], False, panel_candidates[-1][2])
        use_supp = has_supp or (supp_carry and not has_fig and is_coord)
        fn = _prefixed_fig_id(use_supp, raw_num)
        ambig_dim = (
            not eff_fig and not is_s_num and not has_sub_paren and not is_coord
            and raw_num in ("2", "3", "4") and ch == "D"
        )
        if fn is not None:
            panel_candidates.append((fn, ambig_dim, m.end()))
        prev_end = m.end()

    emb_figs = []
    for m in _EMBEDDED_FIG_RX.finditer(raw):
        if m.group("num"):
            has_supp = bool(m.group("supp"))
            fn = _prefixed_fig_id(has_supp, m.group("num"))
            if fn is not None and fn not in emb_figs:
                emb_figs.append(fn)
            if m.group("coord"):
                for cm in re.finditer(r"[Ss]?[1-9]\d?", m.group("coord")):
                    cfn = _prefixed_fig_id(has_supp, cm.group(0))
                    if cfn is not None and cfn not in emb_figs:
                        emb_figs.append(cfn)
        else:
            fn = normalize_figure_id(m.group("snum"))
            if fn is not None and fn not in emb_figs:
                emb_figs.append(fn)

    has_definite = any(not amb for _, amb, _ in panel_candidates) or bool(emb_figs)
    figs_found = []
    for fn, amb, _ in panel_candidates:
        if amb and (has_definite or (exp_norm is not None and exp_norm != fn)):
            continue
        if fn not in figs_found:
            figs_found.append(fn)
    for fn in emb_figs:
        if fn not in figs_found:
            figs_found.append(fn)

    if exp_norm is not None:
        bad_fn = next((fn for fn in figs_found if fn != exp_norm), None)
        if bad_fn is not None:
            return {
                "ok": False,
                "error": f"panels {raw!r} references Figure {bad_fn} but entry sets figure = {exp_norm}",
                "is_qualified": True,
                "figures": [],
                "whole_panels": [],
            }
        if exp_norm not in figs_found:
            figs_found.append(exp_norm)

    if not figs_found:
        return {
            "ok": False,
            "error": f"cannot determine figure number from panels = {raw!r}; write e.g. '4A', 'S2A', or '1A top artwork'",
            "is_qualified": True,
            "figures": [],
            "whole_panels": [],
        }

    return {
        "ok": True,
        "error": None,
        "is_qualified": True,
        "figures": sorted(figs_found, key=figure_sort_key),
        "whole_panels": [],
    }


def _pack_figure_inventory(pack):
    pack_figs = set()
    reproduced_by_panel = {}
    for idx, r in enumerate(pack.recipes):
        info = parse_recipe_panel(r.get("panel"), fallback_id=r.get("id", ""), index=idx)
        fnum = info["figure"]
        pack_figs.add(fnum)
        if info["letters"]:
            for ch in info["letters"]:
                reproduced_by_panel.setdefault((fnum, ch), (r.get("id", "?"), info["panel_display"]))
        elif info.get("unlettered_whole"):
            reproduced_by_panel.setdefault((fnum, ""), (r.get("id", "?"), info["panel_display"]))
    return pack_figs, reproduced_by_panel


def count_panel_strings(panels):
    lettered_by_fig = {}
    unlettered_figs = set()
    raw_other = set()
    for item in panels or ():
        s = str(item or "").strip()
        if not s:
            continue
        parsed = _parse_structured_recipe_panel(s)
        if parsed is None:
            raw_other.add(s)
            continue
        fnum = parsed["figure"]
        if parsed["letters"]:
            lettered_by_fig.setdefault(fnum, set()).update(parsed["letters"])
        else:
            unlettered_figs.add(fnum)
    total = len(raw_other)
    for fnum in set(lettered_by_fig) | unlettered_figs:
        letters = lettered_by_fig.get(fnum)
        total += len(letters) if letters else 1
    return total


def _valid_figure_set(pack_figs, declared_figs, whole_nr_figs):
    valid = set(pack_figs)
    for is_supp in (False, True):
        mk = (lambda n: f"S{n}") if is_supp else (lambda n: n)
        seq_pack = [figure_number_int(f)[1] for f in pack_figs if figure_number_int(f)[0] == is_supp]
        max_p = max(seq_pack, default=0)
        for f in whole_nr_figs:
            s_flag, num = figure_number_int(f)
            if s_flag == is_supp and 1 <= num < max_p:
                valid.add(mk(num))
        nxt = max_p + 1
        while mk(nxt) in declared_figs and mk(nxt) in whole_nr_figs:
            valid.add(mk(nxt))
            nxt += 1
    return valid


def parse_figures_toml(pack):
    raw = getattr(pack, "raw_figures", None) or {}
    titles = {}
    figure_blocks = set()
    figure_published = {}
    not_repro_by_fig = {}
    whole_not_repro_by_fig = {}

    if not isinstance(raw, dict):
        return {
            "titles": titles,
            "figure_blocks": figure_blocks,
            "figure_published": figure_published,
            "not_reproduced_by_fig": not_repro_by_fig,
            "whole_not_reproduced_by_fig": whole_not_repro_by_fig,
        }

    raw_titles = raw.get("titles")
    if isinstance(raw_titles, dict):
        for k, v in raw_titles.items():
            fnum = normalize_figure_id(k) if isinstance(k, str) else None
            if fnum is not None and isinstance(v, str) and v.strip():
                titles[fnum] = " ".join(v.split())

    raw_figs = raw.get("figure")
    if isinstance(raw_figs, list):
        for entry in raw_figs:
            if not isinstance(entry, dict):
                continue
            num = normalize_figure_id(entry.get("number"))
            if num is not None:
                figure_blocks.add(num)
                if isinstance(entry.get("title"), str) and entry["title"].strip():
                    titles[num] = " ".join(entry["title"].split())
                if isinstance(entry.get("published"), str) and entry["published"].strip():
                    figure_published[num] = {"kind": "file", "value": entry["published"].strip()}
                elif isinstance(entry.get("published_data"), str) and entry["published_data"].strip():
                    figure_published[num] = {"kind": "data", "value": entry["published_data"].strip()}

    raw_nr = raw.get("not_reproduced")
    if isinstance(raw_nr, list):
        for entry in raw_nr:
            if not isinstance(entry, dict):
                continue
            p_str = " ".join(str(entry.get("panels") or "").split()).strip()
            r_str = " ".join(str(entry.get("reason") or "").split()).strip()
            exp_fig = normalize_figure_id(entry.get("figure"))
            if not p_str or not r_str:
                continue
            cls = classify_not_reproduced_panels(p_str, explicit_fig=exp_fig)
            if not cls["ok"]:
                continue
            for fn in cls["figures"]:
                not_repro_by_fig.setdefault(fn, []).append({
                    "panels": p_str,
                    "reason": r_str,
                    "is_qualified": cls["is_qualified"],
                })
            for fn, ch in cls["whole_panels"]:
                whole_not_repro_by_fig.setdefault(fn, set()).add(ch)

    return {
        "titles": titles,
        "figure_blocks": figure_blocks,
        "figure_published": figure_published,
        "not_reproduced_by_fig": not_repro_by_fig,
        "whole_not_reproduced_by_fig": whole_not_repro_by_fig,
    }


def summarize_panel_inventory(pack):
    fig_meta = parse_figures_toml(pack)
    has_figures = bool(getattr(pack, "has_figures_file", False) or getattr(pack, "raw_figures", None))
    repro_letters_by_fig = {}
    unlettered_figs = set()
    pack_figs = set()
    for idx, r in enumerate(pack.recipes):
        info = parse_recipe_panel(r.get("panel"), fallback_id=r.get("id", ""), index=idx)
        fnum = info["figure"]
        pack_figs.add(fnum)
        if info["letters"]:
            repro_letters_by_fig.setdefault(fnum, set()).update(info["letters"])
        else:
            unlettered_figs.add(fnum)

    declared_figs = set(fig_meta["titles"]) | set(fig_meta["figure_blocks"])
    whole_nr_figs = set(fig_meta["whole_not_reproduced_by_fig"])
    all_fnums = sorted(_valid_figure_set(pack_figs, declared_figs, whole_nr_figs), key=figure_sort_key)

    total_repro = 0
    total_main = 0
    per_figure = {}
    for fnum in all_fnums:
        repro_letters = repro_letters_by_fig.get(fnum, set())
        has_unlettered = fnum in unlettered_figs
        n_repro_fig = len(repro_letters) + (1 if has_unlettered and not repro_letters else 0)
        whole_unrepro = {c for c in fig_meta["whole_not_reproduced_by_fig"].get(fnum, set()) if c}
        if has_figures:
            all_letters = repro_letters | whole_unrepro
            n_total_fig = len(all_letters) if all_letters else max(1, n_repro_fig)
        else:
            alpha = [c for c in repro_letters if len(c) == 1 and "A" <= c <= "Z"]
            if alpha:
                inferred_span = ord(max(alpha)) - ord("A") + 1
                n_total_fig = max(n_repro_fig, inferred_span)
            else:
                n_total_fig = max(1, n_repro_fig)
        total_repro += n_repro_fig
        total_main += n_total_fig
        per_figure[fnum] = {"reproduced": n_repro_fig, "total": n_total_fig}

    return {
        "figure_numbers": all_fnums,
        "reproduced_figure_numbers": sorted(pack_figs, key=figure_sort_key),
        "reproduced_panels_count": total_repro,
        "total_main_panels_count": total_main,
        "per_figure": per_figure,
    }


def lint_figures(pack, add, where=FIGURES_FILE):
    if getattr(pack, "figures_parse_error", None):
        add("error", "figures.format", f"{where}: invalid TOML ({pack.figures_parse_error})")
        return
    if not getattr(pack, "has_figures_file", False) and not getattr(pack, "raw_figures", None):
        return

    raw = getattr(pack, "raw_figures", None)
    if not isinstance(raw, dict):
        add("error", "figures.format", f"{where}: root must be a TOML table")
        return

    unknown_top = sorted(set(raw) - ALLOWED_TOP_KEYS)
    if unknown_top:
        add(
            "error",
            "figures.format",
            f"{where}: unknown top-level key(s) {', '.join(repr(k) for k in unknown_top)} "
            f"(allowed: {', '.join(sorted(ALLOWED_TOP_KEYS))})",
        )

    pack_figs, reproduced_by_panel = _pack_figure_inventory(pack)
    figs_disp = ", ".join(str(n) for n in sorted(pack_figs, key=figure_sort_key)) or "none"
    open_lic = is_open_figure_license(pack.paper.get("license"))
    open_data_ids = {
        d.get("id") for d in (pack.data or []) if isinstance(d, dict) and d.get("access", "open") == "open" and d.get("id")
    }

    seen_title_figs = set()
    if "titles" in raw:
        t_tbl = raw["titles"]
        if not isinstance(t_tbl, dict):
            add("error", "figures.format", f"{where}: [titles] must be a TOML table mapping figure numbers to titles")
        else:
            for k, v in t_tbl.items():
                fnum = normalize_figure_id(k) if isinstance(k, str) else None
                if fnum is None:
                    add("error", "figures.format", f"{where}: [titles] key {k!r} must be a positive figure id string (e.g. '1' or 'S1')")
                    continue
                if fnum in seen_title_figs:
                    add("error", "figures.duplicate", f"{where}: duplicate title/entry for Figure {fnum}")
                if not isinstance(v, str) or not v.strip():
                    add("error", "figures.title", f"{where}: [titles] entry for Figure {fnum} must be a non-empty string")
                seen_title_figs.add(fnum)

    seen_fig_blocks = set()
    if "figure" in raw:
        f_list = raw["figure"]
        if not isinstance(f_list, list) or any(not isinstance(x, dict) for x in f_list):
            add("error", "figures.format", f"{where}: [[figure]] must be an array of tables")
        else:
            for idx, entry in enumerate(f_list, 1):
                extra = sorted(set(entry) - ALLOWED_FIGURE_KEYS)
                if extra:
                    add("error", "figures.format", f"{where}: [[figure]] #{idx} has unknown key(s) {', '.join(repr(x) for x in extra)}")
                num = normalize_figure_id(entry.get("number"))
                if num is None:
                    add("error", "figures.format", f"{where}: [[figure]] #{idx} requires positive figure 'number' (e.g. 1 or 'S1')")
                    continue
                if num in seen_fig_blocks or (num in seen_title_figs and "title" in entry):
                    add("error", "figures.duplicate", f"{where}: duplicate title/entry for Figure {num}")
                seen_fig_blocks.add(num)
                if "title" in entry and (not isinstance(entry["title"], str) or not entry["title"].strip()):
                    add("error", "figures.title", f"{where}: [[figure]] Figure {num} title must be a non-empty string")
                if "published" in entry or "published_data" in entry:
                    if not open_lic:
                        add(
                            "error",
                            "figures.license",
                            f"{where}: Figure {num} declares a published figure image, but [paper] license is "
                            f"{pack.paper.get('license')!r} (only CC BY or CC0 papers may include published images)",
                        )
                    if "published" in entry:
                        pub_rel = entry["published"]
                        if not _is_plain_filename(pub_rel):
                            add("error", "figures.published", f"{where}: Figure {num} 'published' must be a plain filename")
                    if "published_data" in entry:
                        did = entry["published_data"]
                        if not isinstance(did, str) or did not in open_data_ids:
                            add("error", "figures.published", f"{where}: Figure {num} 'published_data' must name an open [[data]] id")

    parsed_nr_entries = []
    whole_nr_figs = set()
    if "not_reproduced" in raw:
        nr_list = raw["not_reproduced"]
        if not isinstance(nr_list, list) or any(not isinstance(x, dict) for x in nr_list):
            add("error", "figures.format", f"{where}: [[not_reproduced]] must be an array of tables")
        else:
            for idx, entry in enumerate(nr_list, 1):
                extra = sorted(set(entry) - ALLOWED_NOT_REPRO_KEYS)
                if extra:
                    add("error", "figures.format", f"{where}: [[not_reproduced]] #{idx} has unknown key(s) {', '.join(repr(x) for x in extra)}")
                raw_panels = entry.get("panels")
                raw_reason = entry.get("reason")
                raw_fig = entry.get("figure")
                exp_fig = None
                if raw_fig is not None:
                    exp_fig = normalize_figure_id(raw_fig)
                    if exp_fig is None:
                        add("error", "figures.format", f"{where}: [[not_reproduced]] #{idx} 'figure' must be a positive figure id (e.g. 1 or 'S1')")
                if not isinstance(raw_panels, str) or not raw_panels.strip():
                    add("error", "figures.panels", f"{where}: [[not_reproduced]] #{idx} requires a non-empty 'panels' string")
                    continue
                if not isinstance(raw_reason, str) or not raw_reason.strip():
                    add("error", "figures.reason", f"{where}: [[not_reproduced]] #{idx} ({raw_panels.strip()!r}) requires a non-empty 'reason'")
                cls = classify_not_reproduced_panels(raw_panels, explicit_fig=exp_fig)
                if not cls["ok"]:
                    add("error", "figures.panels", f"{where}: [[not_reproduced]] #{idx}: {cls['error']}")
                    continue
                parsed_nr_entries.append((idx, raw_panels.strip(), cls))
                for fnum, _ in cls["whole_panels"]:
                    whole_nr_figs.add(fnum)

    declared_figs = seen_title_figs | seen_fig_blocks
    valid_figs = _valid_figure_set(pack_figs, declared_figs, whole_nr_figs)

    for fnum in sorted(seen_title_figs, key=figure_sort_key):
        if fnum not in valid_figs:
            add(
                "error",
                "figures.unknown_figure",
                f"{where}: Figure {fnum} in [titles] does not exist in pack recipes (have: {figs_disp}) and has no whole-panel [[not_reproduced]] entries",
            )
    for num in sorted(seen_fig_blocks, key=figure_sort_key):
        if num not in valid_figs:
            add(
                "error",
                "figures.unknown_figure",
                f"{where}: Figure {num} in [[figure]] does not exist in pack recipes (have: {figs_disp}) and has no whole-panel [[not_reproduced]] entries",
            )

    seen_whole_unrepro = {}
    for idx, panels_clean, cls in parsed_nr_entries:
        for fnum in cls["figures"]:
            if fnum not in valid_figs:
                add(
                    "error",
                    "figures.unknown_figure",
                    f"{where}: Figure {fnum} in [[not_reproduced]] ({panels_clean!r}) does not exist in pack recipes (have: {figs_disp})",
                )
            elif fnum not in pack_figs and cls["is_qualified"]:
                add(
                    "error",
                    "figures.panels",
                    f"{where}: [[not_reproduced]] #{idx} ({panels_clean!r}): Figure {fnum} has no reproduced recipes, so list whole panels (e.g. '{fnum}A' or '{fnum}A-D') rather than sub-panel callouts",
                )
        for fnum, ch in cls["whole_panels"]:
            owner = reproduced_by_panel.get((fnum, ch)) or reproduced_by_panel.get((fnum, ""))
            if owner is None and ch == "":
                owner = next((v for (fn, _), v in reproduced_by_panel.items() if fn == fnum), None)
            p_tok = f"panel {fnum}{ch}" if ch else f"Figure {fnum}"
            if owner is not None:
                owner_rid, owner_disp = owner
                add(
                    "error",
                    "figures.overlap",
                    f"{where}: {p_tok} in [[not_reproduced]] is already reproduced by recipe "
                    f"{owner_rid!r} ({owner_disp}); qualify sub-panels if only part was excluded (e.g. '{fnum}{ch or 'A'} top artwork')",
                )
            elif (fnum, ch) in seen_whole_unrepro or (fnum, "") in seen_whole_unrepro or (ch == "" and any(fn == fnum for fn, _ in seen_whole_unrepro)):
                add(
                    "error",
                    "figures.duplicate",
                    f"{where}: {p_tok} is listed more than once in [[not_reproduced]]",
                )
            else:
                seen_whole_unrepro[(fnum, ch)] = panels_clean


def _is_plain_filename(name):
    if not isinstance(name, str):
        return False
    s = name.strip()
    return bool(s) and "/" not in s and "\\" not in s and ".." not in s and not s.startswith(".") and Path(s).name == s


def _safe_contained_file(cand, allowed_dir, *, reject_symlinks_strict=False, context="figure file"):
    if cand is None or allowed_dir is None:
        return None
    cand = Path(cand)
    allowed_dir = Path(allowed_dir)
    if allowed_dir.is_symlink() or cand.is_symlink():
        if reject_symlinks_strict:
            raise SystemExit(f"symlink forbidden for {context}: {cand}")
        return None
    if not allowed_dir.is_dir() or not cand.is_file():
        return None
    base_res = allowed_dir.resolve()
    rp = cand.resolve()
    if rp.parent != base_res:
        if reject_symlinks_strict:
            raise SystemExit(f"path escapes {allowed_dir} for {context}: {cand}")
        return None
    if rp.stat().st_size <= 0:
        return None
    return rp


def match_ref_crops(refs_dir, rid, *, exts=FIGURE_EXTS_ORDER):
    if refs_dir is None:
        return []
    base = Path(refs_dir)
    if base.is_symlink() or not base.is_dir():
        return []
    rid_lo = str(rid or "").strip().lower()
    if not rid_lo:
        return []
    matches = []
    for p in sorted(base.iterdir()):
        if exts is not None and p.suffix.lower() not in exts:
            continue
        stem_lo = p.stem.lower()
        if stem_lo != rid_lo and not (stem_lo.startswith(rid_lo) and not stem_lo[len(rid_lo)].isalnum()):
            continue
        rp_ref = _safe_contained_file(p, base)
        if rp_ref is not None:
            matches.append(rp_ref)
    matches.sort(key=lambda p: (0 if p.stem.lower() == f"{rid_lo}-published" else (1 if p.stem.lower() == rid_lo else 2), p.name))
    return matches


def _pick_recipe_figure_file(rdir, res_figures=None):
    rdir = Path(rdir)
    if rdir.is_symlink() or not rdir.is_dir():
        return None
    candidates = []
    if isinstance(res_figures, list):
        for fname in res_figures:
            if not _is_plain_filename(fname):
                continue
            rp = _safe_contained_file(rdir / str(fname).strip(), rdir)
            if rp is not None and rp not in candidates:
                candidates.append(rp)
    for p in sorted(rdir.iterdir()):
        if not _is_plain_filename(p.name) or p.suffix.lower() not in FIGURE_EXTS_ORDER:
            continue
        rp = _safe_contained_file(p, rdir)
        if rp is not None and rp not in candidates:
            candidates.append(rp)
    if not candidates:
        return None
    for ext in FIGURE_EXTS_ORDER:
        for p in candidates:
            if p.suffix.lower() == ext:
                return p
    return candidates[0]


def verify_l1_outputs(reg, pack, l1_root=None):
    problems = []
    if not pack.recipes:
        return False, ["pack has no recipes"]
    h = pack.content_hash()
    l1_rec = verify.record(pack, "l1")
    if not isinstance(l1_rec, dict):
        problems.append("verify/l1.json missing")
        return False, problems
    if l1_rec.get("pack_hash") != h:
        problems.append(f"verify/l1.json is stale (recorded {str(l1_rec.get('pack_hash') or '')[:12]}, current {h[:12]})")
    if not l1_rec.get("pass"):
        problems.append("verify/l1.json is not passing")

    base_l1 = Path(l1_root) if l1_root is not None else (reg.root / "build" / "l1" / pack.slug)
    if not base_l1.is_dir():
        problems.append(f"build/l1/{pack.slug} directory missing")
        return False, problems

    rec_map = l1_rec.get("recipes") if isinstance(l1_rec.get("recipes"), dict) else {}
    for r in pack.recipes:
        rid = r["id"]
        rdir = base_l1 / rid
        if not rdir.is_dir():
            problems.append(f"{rid}: missing output directory build/l1/{pack.slug}/{rid}")
            continue
        l1_entry = rec_map.get(rid)
        if not isinstance(l1_entry, dict) or not l1_entry.get("pass"):
            problems.append(f"{rid}: not passing in verify/l1.json")
            continue
        if l1_entry.get("pack_hash", h) != h:
            problems.append(f"{rid}: stale pack_hash in verify/l1.json")
            continue
        rjson = rdir / "result.json"
        disk_res = None
        if rjson.is_file():
            disk_res = read_json(rjson)
            if not isinstance(disk_res, dict):
                problems.append(f"{rid}: invalid JSON in build/l1/{pack.slug}/{rid}/result.json")
                continue
            if not disk_res.get("pass"):
                problems.append(f"{rid}: result.json in build/l1/{pack.slug}/{rid} is not passing")
                continue
            if disk_res.get("pack_hash") is not None and disk_res.get("pack_hash") != h:
                problems.append(
                    f"{rid}: stale build/l1 output (pack_hash {str(disk_res.get('pack_hash'))[:12]} != {h[:12]})"
                )
                continue
            cur_rh = recipes.recipe_hash(pack, r)
            if disk_res.get("recipe_hash") is not None and disk_res.get("recipe_hash") != cur_rh:
                problems.append(f"{rid}: stale recipe_hash in build/l1/{pack.slug}/{rid}/result.json")
                continue
        fig_file = _pick_recipe_figure_file(
            rdir,
            (disk_res or {}).get("figures") or l1_entry.get("figures"),
        )
        if fig_file is None:
            problems.append(f"{rid}: no figure output (.pdf, .svg, .png, .jpg) in build/l1/{pack.slug}/{rid}")

    return len(problems) == 0, problems


def _format_runtime(where_val, seconds_val, fits_laptop):
    is_hpc = (str(where_val or "").lower() == "hpc") or (not where_val and not fits_laptop)
    place = "HPC cluster" if is_hpc else "laptop"
    if isinstance(seconds_val, (int, float)) and not isinstance(seconds_val, bool) and seconds_val >= 0:
        secs = float(seconds_val)
        if secs < 60:
            t_str = f"{max(1, round(secs))} s" if secs >= 1 else f"{secs:.1f} s"
        elif secs < 3600:
            mins = round(secs / 60)
            t_str = f"{max(1, mins)} min"
        else:
            hrs = int(secs // 3600)
            mins = round((secs % 3600) / 60)
            t_str = f"{hrs} h {mins} min" if mins else f"{hrs} h"
        return f"Ran on {place} ({t_str})"
    return f"Ran on {place}"


def _trim_clause(text, limit=95):
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return ""
    first = re.split(r"(?<=[.;])\s+", clean, maxsplit=1)[0].rstrip(".;")
    if len(first) <= limit:
        return first
    cut = first[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    base = cut or first[:limit]
    while base.count("(") > base.count(")"):
        idx = base.rfind("(")
        if idx >= 18:
            base = base[:idx].rstrip(" ,;:-")
        else:
            return base + "...)"
    return base + "..."


def _clean_recipe_title(raw_title):
    s = " ".join(str(raw_title or "").split()).strip()
    if not (s.endswith("...") or s.endswith("\u2026")):
        return s
    body = s[:-3] if s.endswith("...") else s[:-1]
    if body.count("(") > body.count(")"):
        idx = body.rfind("(")
        if idx > 15:
            return body[:idx].rstrip(" ,;:-")
    if body.endswith(")"):
        return body
    if ";" in body and len(body.split(";")[0]) >= 32:
        return body.rsplit(";", 1)[0].strip()
    if " " in body:
        body = body.rsplit(" ", 1)[0].rstrip(" ,;:-")
    trailing_dangling = {
        "and", "or", "of", "the", "in", "on", "to", "for", "with", "across",
        "vs", "vs.", "x", "+", "a", "an", "et", "all", "three", "four", "two", "five", "six",
    }
    while " " in body:
        last = body.rsplit(" ", 1)[1]
        if last.lower() in trailing_dangling or re.fullmatch(r"\d+[-A-Za-z]*", last):
            body = body.rsplit(" ", 1)[0].rstrip(" ,;:-")
        else:
            break
    return body + "..."


def _summarize_recipe_checks(checks, targets):
    note_by_metric = {}
    for t in targets or ():
        if not t.get("required", True) and t.get("metric") and t.get("note"):
            note_by_metric.setdefault(t["metric"], t["note"])

    req = [c for c in (checks or []) if c.get("required", True)]
    opt = [c for c in (checks or []) if not c.get("required", True)]
    req_ok = sum(1 for c in req if c.get("ok"))
    opt_ok = sum(1 for c in opt if c.get("ok"))
    opt_diff = [c for c in opt if not c.get("ok")]

    if not opt_diff:
        tot_ok = req_ok + opt_ok
        tot_n = len(req) + len(opt)
        word = "check" if tot_n == 1 else "checks"
        return {
            "short": f"Matches the paper: {tot_ok} of {tot_n} {word}",
            "discrepancy": "",
            "req_ok": req_ok,
            "req_total": len(req),
            "opt_ok": opt_ok,
            "opt_diff": 0,
        }

    req_word = "check" if len(req) == 1 else "checks"
    if len(opt_diff) == 1:
        c0 = opt_diff[0]
        m_name = c0.get("metric", "optional check")
        raw_note = c0.get("note") or note_by_metric.get(m_name, "")
        why = _trim_clause(raw_note, limit=82)
        disc = f"{m_name} differs ({why})" if why else f"{m_name} differs in open data"
    else:
        names = ", ".join(c.get("metric", "?") for c in opt_diff[:2])
        more = f" +{len(opt_diff) - 2} more" if len(opt_diff) > 2 else ""
        first_note = next(
            (_trim_clause(c.get("note") or note_by_metric.get(c.get("metric"), ""), limit=68) for c in opt_diff if (c.get("note") or note_by_metric.get(c.get("metric")))),
            "",
        )
        disc = (
            f"{len(opt_diff)} documented open-data differences ({names}{more}: {first_note})"
            if first_note
            else f"{len(opt_diff)} documented open-data differences ({names}{more})"
        )

    return {
        "short": f"Matches {req_ok} of {len(req)} required {req_word}",
        "discrepancy": disc,
        "req_ok": req_ok,
        "req_total": len(req),
        "opt_ok": opt_ok,
        "opt_diff": len(opt_diff),
    }


def _deterministic_timestamps(l1_rec):
    raw = str((l1_rec or {}).get("at") or "").strip()
    if raw:
        try:
            parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
            return parsed.strftime("%Y-%m-%d"), parsed.strftime("D:%Y%m%d%H%M%SZ")
        except ValueError:
            if re.match(r"^\d{4}-\d{2}-\d{2}", raw):
                ymd = raw[:10]
                return ymd, "D:" + ymd.replace("-", "") + "000000Z"
    return "2026-01-01", "D:20260101000000Z"


def _resolve_open_published_figure(reg, pack, fig_num, fig_pub_spec, published_dir=None):
    if not is_open_figure_license(pack.paper.get("license")):
        return None
    refs_root = (reg.root / "refs").resolve()
    env_refs = Path(os.environ["RUNPAPERS_REFS"]).expanduser().resolve() if os.environ.get("RUNPAPERS_REFS") else None

    def _assert_not_in_refs(rp, orig):
        if rp == refs_root or refs_root in rp.parents:
            raise SystemExit(f"refusing to embed {orig} in public PDF: public files never take images from refs/")
        if env_refs and (rp == env_refs or env_refs in rp.parents):
            raise SystemExit(f"refusing to embed {orig} in public PDF: public files never take images from refs/")

    pub_base = Path(published_dir) if published_dir is not None else (reg.root / "build" / "published" / pack.slug)
    if pub_base.is_symlink():
        raise SystemExit(f"published_dir cannot be a symlink: {pub_base}")
    if pub_base.exists():
        rp_base = pub_base.resolve()
        if rp_base == refs_root or refs_root in rp_base.parents or (env_refs and (rp_base == env_refs or env_refs in rp_base.parents)):
            raise SystemExit("published_dir cannot point inside private refs/")

    if isinstance(fig_pub_spec, dict):
        if fig_pub_spec.get("kind") == "data":
            did = fig_pub_spec["value"]
            try:
                d_entry = pack.data_entry(did)
            except KeyError:
                raise SystemExit(f"figures.toml: Figure {fig_num} published_data {did!r} does not exist in [[data]]")
            if d_entry.get("access", "open") != "open":
                raise SystemExit(f"figures.toml: Figure {fig_num} published_data {did!r} must have access = 'open'")
            fname = data.filename(d_entry)
            if not _is_plain_filename(fname):
                raise SystemExit(f"invalid data filename {fname!r} for Figure {fig_num}")
            ddir = data.data_dir(pack.doi)
            cand = _safe_contained_file(ddir / fname, ddir, reject_symlinks_strict=True, context=f"Figure {fig_num} published_data")
            if cand:
                _assert_not_in_refs(cand, ddir / fname)
                return cand
        elif fig_pub_spec.get("kind") == "file":
            raw_val = fig_pub_spec["value"]
            if not _is_plain_filename(raw_val):
                raise SystemExit(
                    f"figures.toml: Figure {fig_num} 'published' must be a plain filename inside build/published/{pack.slug}/ "
                    f"(got {raw_val!r})"
                )
            cand = _safe_contained_file(
                pub_base / raw_val.strip(),
                pub_base,
                reject_symlinks_strict=True,
                context=f"Figure {fig_num} published figure",
            )
            if cand:
                _assert_not_in_refs(cand, pub_base / raw_val.strip())
                return cand

    if pub_base.is_dir():
        fl = str(fig_num).lower()
        stems = list(dict.fromkeys((
            f"figure-{fl}", f"figure{fl}", f"fig-{fl}", f"fig{fl}",
            f"figure-{fig_num}", f"figure{fig_num}", f"fig-{fig_num}", f"fig{fig_num}",
        )))
        for stem in stems:
            for ext in FIGURE_EXTS_ORDER:
                raw_cand = pub_base / f"{stem}{ext}"
                if raw_cand.is_symlink():
                    raise SystemExit(f"symlink forbidden inside published_dir: {raw_cand}")
                cand = _safe_contained_file(raw_cand, pub_base)
                if cand:
                    _assert_not_in_refs(cand, raw_cand)
                    return cand
    return None


def _authors_line(paper):
    first = str(paper.get("first_author") or "").strip()
    senior = str(paper.get("senior_author") or "").strip()
    if first and senior and senior.lower() not in first.lower():
        if "et al" in first.lower():
            return f"{first} (senior author: {senior})"
        return f"{first} ... {senior}"
    if first and "et al" not in first.lower():
        return f"{first} et al."
    return first or senior or "Authors"


def _pack_archive_citation(reg, pack, version):
    h = pack.content_hash()
    rel = verify.record(pack, "release") or {}
    z_doi = None
    for entry in reversed(rel.get("releases") or []):
        if entry.get("version") == version and entry.get("pack_hash") == h:
            z_doi = ((entry.get("published") or {}).get("zenodo") or {}).get("doi")
            if z_doi:
                break
    base_url = (reg.config.get("site", {}) or {}).get("base_url") or "https://runpapers.com"
    page_url = f"{base_url.rstrip('/')}/papers/{pack.slug}/"
    if z_doi:
        return {
            "text": f"RunPapers pack for DOI {pack.doi} (v{version}, Zenodo DOI {z_doi}).",
            "url": f"https://doi.org/{z_doi}",
            "page_url": page_url,
        }
    return {
        "text": f"RunPapers pack for DOI {pack.doi} (v{version}, content hash {h[:12]}).",
        "url": page_url,
        "page_url": page_url,
    }


def build_manifest(
    reg,
    pack,
    *,
    review=False,
    version=None,
    l1_root=None,
    refs_dir=None,
    published_dir=None,
):
    ok, problems = verify_l1_outputs(reg, pack, l1_root=l1_root)
    if not ok:
        raise SystemExit(f"cannot build figures PDF for {pack.doi}: " + "; ".join(problems))

    if getattr(pack, "figures_parse_error", None) or getattr(pack, "has_figures_file", False) or getattr(pack, "raw_figures", None):
        from . import spec

        fig_findings = []
        lint_figures(pack, lambda sev, code, msg: fig_findings.append((sev, code, msg)), where=FIGURES_FILE)
        fgp = pack.dir / FIGURES_FILE
        if fgp.is_file():
            fig_findings.extend(spec.scan_text(fgp.read_text(encoding="utf-8", errors="replace"), FIGURES_FILE))
        fig_errs = [msg for sev, _, msg in fig_findings if sev == "error"]
        if fig_errs:
            raise SystemExit(f"cannot build figures PDF for {pack.doi}: " + "; ".join(fig_errs))

    use_version = str(version or pack.version)
    h = pack.content_hash()
    l1_rec = verify.record(pack, "l1") or {}
    build_date, pdf_date = _deterministic_timestamps(l1_rec)
    base_l1 = Path(l1_root) if l1_root is not None else (reg.root / "build" / "l1" / pack.slug)
    fig_meta = parse_figures_toml(pack)

    refs_base = None
    if review:
        raw_refs = Path(refs_dir) if refs_dir is not None else Path(os.environ.get("RUNPAPERS_REFS", reg.root / "refs"))
        refs_base = (raw_refs / pack.slug) if (raw_refs / pack.slug).is_dir() else raw_refs

    rec_map = l1_rec.get("recipes") or {}
    grouped = {}
    for idx, r in enumerate(pack.recipes):
        rid = r["id"]
        p_info = parse_recipe_panel(r.get("panel"), fallback_id=rid, index=idx)
        rdir = base_l1 / rid
        disk_res = read_json(rdir / "result.json") or {}
        l1_entry = rec_map.get(rid) or {}
        checks = disk_res.get("checks") or l1_entry.get("checks") or []
        where_val = disk_res.get("where") or l1_entry.get("where")
        secs_val = disk_res.get("seconds") if disk_res.get("seconds") is not None else l1_entry.get("seconds")
        fig_path = _pick_recipe_figure_file(rdir, disk_res.get("figures") or l1_entry.get("figures"))
        chk_sum = _summarize_recipe_checks(checks, pack.targets_for(rid))
        runtime_txt = _format_runtime(where_val, secs_val, verify.fits_ci(pack, r))

        ref_crop_path = None
        if review:
            matches = match_ref_crops(refs_base, rid, exts=FIGURE_EXTS_ORDER)
            if matches:
                ref_crop_path = str(matches[0])

        grouped.setdefault(p_info["figure"], []).append({
            "id": rid,
            "figure": p_info["figure"],
            "label": p_info["label"],
            "letters": p_info["letters"],
            "panel_display": p_info["panel_display"],
            "sort_key": p_info["sort_key"],
            "title": _clean_recipe_title(r.get("title") or rid),
            "image_path": str(fig_path.resolve()),
            "image_ext": fig_path.suffix.lower(),
            "ref_crop_path": ref_crop_path,
            "match_short": chk_sum["short"],
            "discrepancy": chk_sum["discrepancy"],
            "runtime": runtime_txt,
            "req_ok": chk_sum["req_ok"],
            "req_total": chk_sum["req_total"],
            "opt_ok": chk_sum["opt_ok"],
            "opt_diff": chk_sum["opt_diff"],
        })

    paper = pack.paper
    pmcid = str(paper.get("pmcid") or "").strip().upper()
    pmid = str(paper.get("pmid") or "").strip()
    open_lic = is_open_figure_license(paper.get("license"))

    inv = summarize_panel_inventory(pack)
    has_figures = bool(getattr(pack, "has_figures_file", False) or getattr(pack, "raw_figures", None))
    figures_list = []
    total_repro_panels = inv["reproduced_panels_count"]
    total_main_panels = inv["total_main_panels_count"]

    for fnum in inv["figure_numbers"]:
        panels = sorted(grouped.get(fnum, []), key=lambda x: x["sort_key"])
        for p in panels:
            p.pop("sort_key", None)

        repro_letters = set()
        for p in panels:
            if p["letters"]:
                repro_letters.update(p["letters"])

        fig_counts = inv["per_figure"][fnum]
        n_repro_fig = fig_counts["reproduced"]
        n_total_fig = fig_counts["total"]
        unrepro_entries = fig_meta["not_reproduced_by_fig"].get(fnum, [])

        repro_labels_str = ", ".join(p["label"] or f"Fig {fnum}" for p in panels) if panels else "—"
        if unrepro_entries:
            not_repro_short = ", ".join(e["panels"] for e in unrepro_entries)
        elif not has_figures and n_total_fig > n_repro_fig:
            alpha = [c for c in repro_letters if len(c) == 1 and "A" <= c <= "Z"]
            gaps = [chr(c) for c in range(ord("A"), ord(max(alpha)) + 1) if chr(c) not in repro_letters] if alpha else []
            not_repro_short = ", ".join(f"{fnum}{g}" for g in gaps) if gaps else "—"
        else:
            not_repro_short = "—"

        if not panels:
            reasons = [_trim_clause(e["reason"], limit=68) for e in unrepro_entries if e.get("reason")]
            if len(reasons) == 1:
                fig_match_summary = f"Not reproduced ({reasons[0]})"
            elif reasons:
                fig_match_summary = f"Not reproduced ({reasons[0]}; +{len(reasons) - 1} more)"
            else:
                fig_match_summary = "Not reproduced"
        else:
            fig_req_ok = sum(p["req_ok"] for p in panels)
            fig_req_tot = sum(p["req_total"] for p in panels)
            fig_opt_ok = sum(p["opt_ok"] for p in panels)
            fig_opt_diff = sum(p["opt_diff"] for p in panels)
            if fig_opt_diff == 0:
                tot_c = fig_req_tot + fig_opt_ok
                tot_ok = fig_req_ok + fig_opt_ok
                c_word = "check" if tot_c == 1 else "checks"
                fig_match_summary = f"Matches the paper: {tot_ok} of {tot_c} {c_word}"
            else:
                d_word = "discrepancy" if fig_opt_diff == 1 else "discrepancies"
                r_word = "check" if fig_req_tot == 1 else "checks"
                fig_match_summary = f"Matches {fig_req_ok} of {fig_req_tot} required {r_word} ({fig_opt_diff} known {d_word})"

        compare_url = (
            f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/#fig{str(fnum).lower()}"
            if pmcid
            else f"https://doi.org/{pack.doi}"
        )

        pub_fig_path = None
        if not review and open_lic:
            resolved_pub = _resolve_open_published_figure(
                reg,
                pack,
                fnum,
                fig_meta["figure_published"].get(fnum),
                published_dir=published_dir,
            )
            if resolved_pub is not None:
                pub_fig_path = str(resolved_pub)

        figures_list.append({
            "number": fnum,
            "heading": f"Figure {fnum}",
            "title": fig_meta["titles"].get(fnum, ""),
            "reproduced_labels": repro_labels_str,
            "not_reproduced_short": not_repro_short,
            "not_reproduced": unrepro_entries,
            "match_summary": fig_match_summary,
            "compare_url": compare_url,
            "compare_label": f"Compare with Figure {fnum} in the paper",
            "published_figure_path": pub_fig_path,
            "panels": panels,
        })

    install_cmd = (reg.config.get("site", {}) or {}).get("install_cmd") or "uvx runpapers"
    data_sources = []
    seen_src = set()
    for d in pack.data or []:
        src = str(d.get("source") or d.get("id") or "").strip()
        lic = str(d.get("license") or "terms at source").strip()
        acc = str(d.get("access") or "open").strip()
        key = (src, lic, acc)
        if src and key not in seen_src:
            seen_src.add(key)
            data_sources.append({"source": src, "license": lic, "access": acc})

    brand_fonts_dir = reg.root / "brand" / "fonts"
    if not brand_fonts_dir.is_dir():
        repo_fonts = Path(__file__).resolve().parents[2] / "brand" / "fonts"
        if repo_fonts.is_dir():
            brand_fonts_dir = repo_fonts

    return {
        "mode": "review" if review else "public",
        "rp_version": __version__,
        "doi": pack.doi,
        "doi_url": f"https://doi.org/{pack.doi}",
        "pmid": pmid or None,
        "pmid_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
        "pmcid": pmcid or None,
        "pmcid_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None,
        "slug": pack.slug,
        "title": " ".join(str(pack.title or pack.doi).split()),
        "authors": _authors_line(paper),
        "journal": str(paper.get("journal") or "").strip(),
        "year": str(paper.get("year") or "").strip(),
        "paper_license": str(paper.get("license") or "unknown").strip(),
        "open_figure_license": open_lic,
        "pack_version": use_version,
        "pack_hash": h,
        "pack_hash_short": h[:12],
        "pack_summary": " ".join(str((pack.meta.get("pack") or {}).get("summary") or "").split()),
        "pack_license": str((pack.meta.get("pack") or {}).get("license") or "CC-BY-4.0").strip(),
        "code_license": str((pack.meta.get("pack") or {}).get("code_license") or "MIT").strip(),
        "build_date": build_date,
        "pdf_date": pdf_date,
        "reproduced_panels_count": total_repro_panels,
        "total_main_panels_count": total_main_panels,
        "panels_headline": (
            f"{total_repro_panels} of {total_main_panels} "
            f"{'figure' if any(is_supp_figure(fn) for fn in inv['figure_numbers']) else 'main-figure'} panels reproduced"
        ),
        "copy_prompt": (
            f"Use RunPapers to work with the data of DOI {pack.doi}: "
            f"reproduce a figure, then answer my question."
        ),
        "get_command": f"uvx runpapers get {pack.doi}",
        "paper_citation": (
            f"{_authors_line(paper)} ({paper.get('year', '')}). {pack.title}. "
            f"{paper.get('journal', '')}."
        ),
        "pack_citation": _pack_archive_citation(reg, pack, use_version),
        "data_sources": data_sources,
        "fonts_dir": str(brand_fonts_dir) if brand_fonts_dir.is_dir() else None,
        "figures": figures_list,
    }


def default_pdf_path(reg, pack, *, review=False, version=None):
    use_version = str(version or pack.version)
    if review:
        return reg.root / "build" / "gallery" / pack.slug / "review.pdf"
    return reg.root / "build" / "release" / pack.slug / use_version / f"runpapers-{pack.slug}-v{use_version}-figures.pdf"


def _pdf_builder_cmd(script_path):
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin, str(script_path)
    raise SystemExit("`uv` is required to run the PEP 723 PDF builder script (`_pdf_builder.py`)")


def build_pdf(
    reg,
    pack,
    *,
    out=None,
    review=False,
    version=None,
    l1_root=None,
    refs_dir=None,
    published_dir=None,
):
    use_version = str(version or pack.version)
    target = Path(out) if out is not None else default_pdf_path(reg, pack, review=review, version=use_version)
    target.parent.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(
        reg,
        pack,
        review=review,
        version=use_version,
        l1_root=l1_root,
        refs_dir=refs_dir,
        published_dir=published_dir,
    )

    script_path = Path(__file__).resolve().parent / "_pdf_builder.py"
    if not script_path.is_file():
        raise SystemExit(f"PDF builder script missing: {script_path}")
    uv_bin, script_str = _pdf_builder_cmd(script_path)

    run_env = dict(os.environ)
    run_env["PYTHONHASHSEED"] = "0"
    run_env["TZ"] = "UTC"
    tmp_dir, used_fb = data.mkdtemp(prefix="rp-figpdf-", env=run_env, with_status=True)
    try:
        manifest_path = tmp_dir / "manifest.json"
        tmp_pdf = tmp_dir / "out.pdf"
        meta_out = tmp_dir / "meta.json"
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")

        if used_fb:
            sub_tmp = tmp_dir / "tmp"
            sub_tmp.mkdir(parents=True, exist_ok=True)
            for k in ("TMPDIR", "TEMP", "TMP"):
                run_env[k] = str(sub_tmp)
            run_env.setdefault("RUNPAPERS_FONT_CACHE", str(data.cache_root(run_env) / "fonts-static-v2"))
        else:
            run_env.setdefault("RUNPAPERS_FONT_CACHE", str(tmp_dir.parent / "rp-static-fonts-v2"))

        cmd_offline = [uv_bin, "run", "--quiet", "--offline", "--script", script_str, str(manifest_path), str(tmp_pdf), str(meta_out)]
        proc = subprocess.run(cmd_offline, env=run_env, capture_output=True, text=True)
        if proc.returncode != 0:
            cmd_online = [uv_bin, "run", "--quiet", "--script", script_str, str(manifest_path), str(tmp_pdf), str(meta_out)]
            proc2 = subprocess.run(cmd_online, env=run_env, capture_output=True, text=True)
            if proc2.returncode != 0:
                detail = (proc2.stderr or proc2.stdout or proc.stderr or "PDF builder failed").strip()
                raise SystemExit(f"failed to build figures PDF for {pack.doi}: {detail}")

        if not tmp_pdf.is_file() or tmp_pdf.stat().st_size == 0:
            raise SystemExit(f"failed to build figures PDF for {pack.doi}: builder produced no output")

        shutil.move(str(tmp_pdf), str(target))
        meta = read_json(meta_out) or {}
    finally:
        data.cleanup_temp_dir(tmp_dir)

    size_b = target.stat().st_size
    sha = sha256_file(target)
    pages = int(meta.get("pages") or 0)
    if pages <= 0:
        raw_bytes = target.read_bytes()
        pages = max(1, len(re.findall(rb"/Type\s*/Page\b", raw_bytes)))

    return {
        "doi": pack.doi,
        "mode": "review" if review else "public",
        "version": use_version,
        "pack_hash": manifest["pack_hash"],
        "path": str(target),
        "file": target.name,
        "filename": target.name,
        "sha256": sha,
        "pages": pages,
        "bytes": size_b,
        "size_bytes": size_b,
    }
