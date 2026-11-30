"""Calcula las métricas del 5.1 a partir del manifiesto y de results/5_1/raw/.

Estructura esperada de raw/ (la crean los runners):
  raw/via_a_known/<id>.json|.rttm    Vía A con num_speakers conocido (min = max = n)
  raw/via_a_unknown/<id>.json|.rttm  Vía A con min 1 / max 6
  raw/via_a_asr/<id>.json            Vía A sin diarizar (archivos solo de WER)
  raw/whisper_small/<id>.json        línea base Whisper small (solo WER)
  raw/via_b/run1/<id>.json|.rttm     Vía B, Fase 1 (run2/run3 para estabilidad)
  raw/via_b_reconciled/run1/<id>.rttm  Vía B reconciliada por embeddings

DER principal sin los 2 audios de CALLHOME sin voz (AUDIO_SIN_VOZ, n = 18); el resumen repite el DER con los 20.
Salidas: metrics_per_file.csv, metrics_summary.csv, stats_tests.csv, estabilidad_via_b.csv
Las filas solo se generan si existen las salidas en crudo: nada se rellena a mano.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from arraigo import manifest, metrics
from arraigo.gemini_agentic import CHUNK_MIN

RES = Path("results/5_1")
RAW = RES / "raw"
DER_CONFIGS = {"a_collar0.25_sinsolap": (0.25, True), "b_collar0_consolap": (0.0, False)}
WER_SYSTEMS = {"via_a": ["via_a_asr", "via_a_known"], "whisper_small": ["whisper_small"],
               "via_b": ["via_b/run1"]}


# Decisión del investigador (2026-11-06, discrepancia #46): estos dos audios de CALLHOME son ruido estacionario
# (la Vía A no encuentra voz). El DER principal es con n = 18; con los 20 se da como sensibilidad.
AUDIO_SIN_VOZ = {"callhome_spa_01", "callhome_spa_16"}
CON_SIN_VOZ = " · 20 archivos (incl. 2 sin voz)"

EXCLUIDOS = []  # salidas de la Vía B con bloques sin procesar (cuota, error de API o JSON inválido)


def via_b_incompleto(sysdir, fid):
    """Motivo si alguna llamada de la Vía B no produjo un bloque válido; None si está completo."""
    p = RAW / sysdir / f"{fid}.json"
    if not sysdir.startswith("via_b") or not p.exists():
        return None
    meta = json.loads(p.read_text(encoding="utf-8")).get("meta", {})
    bloques = meta.get("bloques", [])
    # La comparación acústica excluye las salidas que solo cubren parte del archivo.
    malos = [b["bloque"] for b in bloques if not b.get("json_valido") or b.get("error_api")]
    esperados = meta.get("estimacion_previa", {}).get("bloques", len(bloques))
    if malos or len(bloques) < esperados:
        return f"bloques fallidos {malos} de {esperados}"
    return None


def _excluir(sysdir, fid):
    motivo = via_b_incompleto(sysdir, fid)
    if motivo and (sysdir, fid) not in {(e["salida"], e["id"]) for e in EXCLUIDOS}:
        EXCLUIDOS.append({"salida": sysdir, "id": fid, "motivo": motivo})
    return motivo is not None


def hyp_text(sysdir, fid):
    p = RAW / sysdir / f"{fid}.json"
    if not p.exists() or _excluir(sysdir, fid):
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    segs = d.get("segments", [])
    if sysdir.startswith("via_b"):  # orden temporal por si Gemini desordena dentro de un bloque
        from arraigo.gemini_agentic import ts_to_seconds
        segs = sorted(segs, key=lambda s: (s.get("_bloque", 0), ts_to_seconds(s.get("timestamp_start")) or 0))
    return " ".join(s.get("text", "") for s in segs)


def first_existing(sysdirs, fid):
    for sd in sysdirs:
        t = hyp_text(sd, fid)
        if t is not None:
            return sd, t
    return None, None


def der_rows(row, ref):
    out = []
    fid, dur = row["id"], float(row["duracion_s"])
    hyps = {"via_a_known": RAW / "via_a_known" / f"{fid}.rttm",
            "via_a_unknown": RAW / "via_a_unknown" / f"{fid}.rttm",
            "via_b_sin_reconciliar": RAW / "via_b/run1" / f"{fid}.rttm",
            "via_b_reconciliado_emb": RAW / "via_b_reconciled/run1" / f"{fid}.rttm"}
    from pyannote.core import Annotation
    for sysname, path in hyps.items():
        if not path.exists() or (sysname.startswith("via_b") and _excluir("via_b/run1", fid)):
            continue
        hyp = metrics.load_rttm(path).get(fid, Annotation(uri=fid))
        for cname, (collar, skip) in DER_CONFIGS.items():
            d = metrics.der_detail(ref, hyp, collar, skip)
            out.append({"id": fid, "sistema": sysname, "metrica": "DER", "config": cname, **d})
            if sysname == "via_b_sin_reconciliar":
                from arraigo.reconcile import der_oracle_per_block
                o = der_oracle_per_block(ref, hyp, CHUNK_MIN * 60, dur, collar, skip)
                out.append({"id": fid, "sistema": "via_b_oraculo_por_bloque", "metrica": "DER",
                            "config": cname, **o})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    rows = manifest.read()
    per_file = []
    for row in rows:
        fid = row["id"]
        if row.get("referencia"):
            ref_txt = Path(row["referencia"]).read_text(encoding="utf-8")
            for sysname, dirs in WER_SYSTEMS.items():
                sd, hyp = first_existing(dirs, fid)
                if hyp is not None:
                    per_file.append({"id": fid, "dataset": row["origen"], "sistema": sysname, "metrica": "WER",
                                     "config": sd, **metrics.wer_detail(ref_txt, hyp)})
        if row.get("referencia_rttm"):
            ref = metrics.load_rttm(row["referencia_rttm"])[fid]
            for r in der_rows(row, ref):
                r["dataset"] = row["origen"]
                per_file.append(r)

    if not per_file:
        print("No hay salidas en raw/ todavía: no se escribe nada.")
        return
    keys = sorted({k for r in per_file for k in r}, key=lambda k: (k not in ("id", "dataset", "sistema", "metrica", "config"), k))
    with (RES / "metrics_per_file.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_file)

    # ---- resumen: tasa agregada + IC bootstrap por (dataset, sistema, métrica, config DER)
    summary, groups = [], {}
    for r in per_file:
        cfg = r["config"] if r["metrica"] == "DER" else ""
        if r["metrica"] == "DER":
            groups.setdefault((r["dataset"] + CON_SIN_VOZ, r["sistema"], r["metrica"], cfg), []).append(r)
            if r["id"] in AUDIO_SIN_VOZ:
                continue
        groups.setdefault((r["dataset"], r["sistema"], r["metrica"], cfg), []).append(r)
        if r["metrica"] == "WER":
            groups.setdefault(("TOTAL (WER)", r["sistema"], r["metrica"], cfg), []).append(r)
    for (ds, sysname, met, cfg), rs in sorted(groups.items()):
        kinds = ["wer", "cer"] if met == "WER" else ["der"]
        for kind in kinds:
            pt, lo, hi = metrics.bootstrap_ci(rs, kind, a.n_boot)
            extra = {}
            if kind == "wer":
                n = sum(x["N"] for x in rs)
                extra = {k: round(sum(x[k] for x in rs) / n, 4) for k in ("S", "D", "I")}
            if kind == "der":
                t = sum(x["total"] for x in rs)
                extra = {"FA": round(sum(x["false_alarm"] for x in rs) / t, 4),
                         "MISS": round(sum(x["missed"] for x in rs) / t, 4),
                         "CONF": round(sum(x["confusion"] for x in rs) / t, 4)}
            summary.append({"dataset": ds, "sistema": sysname, "metrica": kind.upper(), "config": cfg,
                            "valor": round(pt, 4), "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4),
                            "n_archivos": len(rs), **extra})
    sk = ["dataset", "sistema", "metrica", "config", "valor", "ic95_lo", "ic95_hi", "n_archivos",
          "S", "D", "I", "FA", "MISS", "CONF"]
    with (RES / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sk)
        w.writeheader()
        w.writerows(summary)

    # ---- Wilcoxon pareado Vía A vs Vía B (y vs Whisper small) por archivo
    tests = []
    for met, kind, pairs in [("WER", "wer", [("via_a", "via_b"), ("via_a", "whisper_small")]),
                             ("DER", "der", [("via_a_known", "via_b_sin_reconciliar"),
                                             ("via_a_known", "via_b_reconciliado_emb")])]:
        for cfg in ([""] if met == "WER" else list(DER_CONFIGS)):
            for s1, s2 in pairs:
                v1 = {r["id"]: r[kind] for r in per_file if r["id"] not in AUDIO_SIN_VOZ and r["metrica"] == met and r["sistema"] == s1 and (not cfg or r["config"] == cfg)}
                v2 = {r["id"]: r[kind] for r in per_file if r["id"] not in AUDIO_SIN_VOZ and r["metrica"] == met and r["sistema"] == s2 and (not cfg or r["config"] == cfg)}
                common = sorted(set(v1) & set(v2))
                if common:
                    t = metrics.wilcoxon_paired([v1[i] for i in common], [v2[i] for i in common])
                    tests.append({"metrica": met, "config": cfg, "sistema_1": s1, "sistema_2": s2, **t})
    if tests:
        with (RES / "stats_tests.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tests[0]))
            w.writeheader()
            w.writerows(tests)

    # ---- estabilidad Vía B: run1..runN sobre la submuestra (WER y DER, configuración a)
    stab, ids = [], _stability_ids()
    runs = sorted(p.name for p in (RAW / "via_b").glob("run*")) if (RAW / "via_b").exists() else []
    for run in runs:
        wrs, drs = [], []
        for row in rows:
            if row["id"] not in ids:
                continue
            t = hyp_text(f"via_b/{run}", row["id"])
            if row.get("referencia") and t is not None:
                wrs.append(metrics.wer_detail(Path(row["referencia"]).read_text(encoding="utf-8"), t))
            hp = RAW / "via_b" / run / f"{row['id']}.rttm"
            if row.get("referencia_rttm") and row["id"] not in AUDIO_SIN_VOZ and hp.exists() and not _excluir(f"via_b/{run}", row["id"]):
                from pyannote.core import Annotation
                ref = metrics.load_rttm(row["referencia_rttm"])[row["id"]]
                hyp = metrics.load_rttm(hp).get(row["id"], Annotation(uri=row["id"]))
                drs.append(metrics.der_detail(ref, hyp, *DER_CONFIGS["a_collar0.25_sinsolap"]))
        stab.append({"run": run, "n_archivos": len(wrs) or len(drs),
                     "WER": round(metrics.pooled(wrs, "wer"), 4) if wrs else "",
                     "DER_a_sin_reconciliar": round(metrics.pooled(drs, "der"), 4) if drs else ""})
    if stab:
        for k in ("WER", "DER_a_sin_reconciliar"):
            vals = [s[k] for s in stab if s.get(k, "") != ""]
            if len(vals) > 1:
                stab.append({"run": f"{k}: media / sd / rango", "n_archivos": "",
                             k: f"{np.mean(vals):.4f} / {np.std(vals, ddof=1):.4f} / {max(vals) - min(vals):.4f}"})
        with (RES / "estabilidad_via_b.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run", "n_archivos", "WER", "DER_a_sin_reconciliar"], restval="")
            w.writeheader()
            w.writerows(stab)
    sensitivity_foreign(rows, a.n_boot)
    with (RES / "excluidos_incompletos.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["salida", "id", "motivo"])
        w.writeheader()
        w.writerows(EXCLUIDOS)
    print(f"Excluidos por bloques incompletos: {[(e['salida'], e['id']) for e in EXCLUIDOS]}")
    print(f"{len(per_file)} filas por archivo, {len(summary)} filas de resumen -> {RES}")


def sensitivity_foreign(rows, n_boot):
    """WER sin los enunciados cuyo audio no es español (enunciados_no_espanol.csv). Análisis aparte."""
    p = RES / "enunciados_no_espanol.csv"
    if not p.exists():
        return
    excl = {}
    for r in csv.DictReader(p.open(encoding="utf-8")):
        if r["excluir_sensibilidad"] == "True":
            excl.setdefault(r["id"], set()).add(int(r["idx_enunciado"]))
    per = {}
    for row in rows:
        if not row.get("referencia"):
            continue
        utts = json.loads(Path(row["referencia"].replace(".ref.txt", ".utts.json")).read_text(encoding="utf-8"))
        for sysname, dirs in WER_SYSTEMS.items():
            _, hyp = first_existing(dirs, row["id"])
            if hyp is None:
                continue
            d = metrics.wer_detail_masked([u["text"] for u in utts], hyp, excl.get(row["id"], set()))
            per.setdefault((row["origen"], sysname), []).append(d)
    out = []
    for (ds, sysname), rs in sorted(per.items()):
        pt, lo, hi = metrics.bootstrap_ci(rs, "wer", n_boot)
        out.append({"dataset": ds, "sistema": sysname, "metrica": "WER_sin_enunciados_no_espanol",
                    "valor": round(pt, 4), "ic95_lo": round(lo, 4), "ic95_hi": round(hi, 4), "n_archivos": len(rs),
                    "enunciados_excluidos": sum(r["enunciados_excluidos"] for r in rs)})
    with (RES / "metrics_sensibilidad_idioma.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def _stability_ids():
    p = RES / "submuestra_estabilidad.txt"
    return set(p.read_text().split()) if p.exists() else set()


if __name__ == "__main__":
    main()
