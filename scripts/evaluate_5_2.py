"""Calcula las métricas del 5.2 a partir de results/5_2/raw/ y de las anotaciones (si existen).

Salidas (results/5_2/): metrics_summary.csv, mcnemar.csv, kappa.csv, estabilidad_via_b.csv,
confianza.csv, confusion_*.png. Solo se calculan las filas cuyos datos existen; nada se rellena a mano.

Conjunto común: en cada comparación se usan solo los ítems con predicción de todos los sistemas
comparados (la Vía A descarta textos de < 5 caracteres; la Vía B puede tener lotes pendientes).
"""
import csv
import json
from pathlib import Path

import numpy as np

from arraigo import affect_metrics as am
from arraigo.gemini_labels import collect, majority

RES = Path("results/5_2")
RAW = RES / "raw"
DATA = Path("data/5_2")
ANN = Path("annotation/5_2")
POL = ["POS", "NEU", "NEG"]
EMO = ["Alegría", "Tristeza", "Enfado", "Miedo", "Sorpresa", "Disgusto", "Neutral"]
MAP = json.loads((RES / "label_mapping.json").read_text(encoding="utf-8"))
EMO_MAP = MAP["emocion"]["via_a_pysentimiento_y_emoevent"]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if Path(p).exists() else None


def by_id(rows, field):
    return {r["id"]: r[field] for r in rows or [] if r.get(field)}


def via_b(name, field, fallback):
    """Etiquetas por pasada y voto mayoritario. Devuelve (mayoritario, [pasada1, pasada2, pasada3], n_empates)."""
    d = RAW / f"via_b_{name}"
    if not d.exists():
        return {}, [], 0
    passes = [{k: v[field] for k, v in collect(d, k).items()} for k in (1, 2, 3)]
    ids = set().union(*[set(p) for p in passes])
    maj, ties = {}, 0
    for i in ids:
        labs = [p.get(i) for p in passes]
        if sum(x is not None for x in labs) < 3:  # el voto se calcula solo con las 3 pasadas completas
            continue
        lab, tie = majority(labs, fallback)
        maj[i], ties = lab, ties + tie
    return maj, passes, ties


def evaluate(name, gold, systems, labels, task, summary, confusions=True):
    """systems: {nombre: {id: etiqueta}}. Evalúa cada sistema sobre el conjunto común a todos."""
    systems = {k: v for k, v in systems.items() if v}
    if not systems:
        return []
    # Todos los sistemas de esta comparación usan los mismos ítems de referencia, incluso con lotes incompletos.
    common = sorted(set(gold).intersection(*[set(v) for v in systems.values()]))
    g = [gold[i] for i in common]
    for sname, pred in systems.items():
        p = [pred[i] for i in common]
        s = am.scores(g, p, labels)
        ci = am.bootstrap_ci(g, p, labels)
        summary.append({"conjunto": name, "tarea": task, "sistema": sname, "n": len(common),
                        "accuracy": round(s["accuracy"], 4), "acc_ic95": f"{ci['accuracy'][0]:.4f}–{ci['accuracy'][1]:.4f}",
                        "macro_f1": round(s["macro_f1"], 4), "f1_ic95": f"{ci['macro_f1'][0]:.4f}–{ci['macro_f1'][1]:.4f}",
                        **{k: round(v, 4) for k, v in s.items() if k.startswith("f1_")},
                        "comparado_con": "+".join(sorted(systems))})
        if confusions:
            am.confusion_png(g, p, labels, f"{sname} · {name} · {task} (n={len(common)})",
                             RES / f"confusion_{name}_{task}_{sname}.png")
    return common


def main():
    summary, mcn, kap, stab, conf = [], [], [], [], []
    tass = {r["id"]: r["gold"] for r in read(DATA / "tass2020_test.csv")}
    tass_sub_ids = {r["id"] for r in read(DATA / "tass2020_test_sub1000.csv")}
    emo = {r["id"]: EMO_MAP[r["gold"]] for r in read(DATA / "emoevent_es_test.csv")}

    va_t = by_id(read(RAW / "via_a_tass.csv"), "polaridad")
    va_e = by_id(read(RAW / "via_a_emoevent.csv"), "emocion")
    nt = by_id(read(RAW / "nlptown_es_tass.csv"), "polaridad")
    pb = by_id(read(RAW / "nlptown_puente_en_tass_sub.csv"), "polaridad")
    vb_t, vb_t_passes, ties_t = via_b("tass_sub", "sentiment", "NEU")
    vb_e, vb_e_passes, ties_e = via_b("emoevent", "emotion", "Neutral")

    # 1) test completos: Vía A y nlptown (a)
    evaluate("tass_test_completo", tass, {"via_a": va_t, "nlptown_es": nt}, POL, "polaridad", summary)
    evaluate("emoevent_test", emo, {"via_a": va_e}, EMO, "emocion", summary)
    # 2) submuestra TASS: todos los sistemas sobre el mismo conjunto
    sub_gold = {i: tass[i] for i in tass_sub_ids}
    sub = lambda d: {i: v for i, v in d.items() if i in tass_sub_ids}  # noqa: E731
    sys_sub = {"via_a": sub(va_t), "nlptown_es": sub(nt), "nlptown_puente_en": pb, "via_b": vb_t}
    common = evaluate("tass_sub1000", sub_gold, sys_sub, POL, "polaridad", summary)
    if vb_e:
        evaluate("emoevent_test", emo, {"via_a": va_e, "via_b": vb_e}, EMO, "emocion", summary)

    # 3) McNemar y kappa A–B (sobre ítems comunes)
    for name, gold, a, b, labs, task in (("tass_sub1000", sub_gold, sub(va_t), vb_t, POL, "polaridad"),
                                         ("emoevent_test", emo, va_e, vb_e, EMO, "emocion")):
        ids = sorted(set(gold) & set(a) & set(b))
        if not ids:
            continue
        mcn.append({"conjunto": name, "tarea": task, "A": "via_a", "B": "via_b", "n": len(ids),
                    **am.mcnemar([gold[i] for i in ids], [a[i] for i in ids], [b[i] for i in ids])})
        k, lo, hi = am.kappa_ci([a[i] for i in ids], [b[i] for i in ids])
        kap.append({"conjunto": name, "tarea": task, "par": "via_a vs via_b", "tipo": "Cohen", "n": len(ids),
                    "kappa": round(k, 4), "ic95": f"{lo:.4f}–{hi:.4f}"})
        if task == "polaridad":
            k, lo, hi = am.kappa_ci([a[i] for i in ids], [b[i] for i in ids], weights="linear", ordinal=True)
            kap.append({"conjunto": name, "tarea": task, "par": "via_a vs via_b", "tipo": "Cohen ponderado lineal",
                        "n": len(ids), "kappa": round(k, 4), "ic95": f"{lo:.4f}–{hi:.4f}"})
    if common and "via_a" in sys_sub and pb:
        for other in ("nlptown_es", "nlptown_puente_en"):
            ids = sorted(set(sub_gold) & set(sys_sub["via_a"]) & set(sys_sub[other]))
            mcn.append({"conjunto": "tass_sub1000", "tarea": "polaridad", "A": "via_a", "B": other, "n": len(ids),
                        **am.mcnemar([sub_gold[i] for i in ids], [sys_sub["via_a"][i] for i in ids],
                                     [sys_sub[other][i] for i in ids])})

    # 4) estabilidad de la Vía B entre pasadas
    for name, passes, labs, ties in (("tass_sub1000", vb_t_passes, POL, ties_t), ("emoevent_test", vb_e_passes, EMO, ties_e)):
        if len(passes) == 3 and all(passes):
            ids = sorted(set(passes[0]) & set(passes[1]) & set(passes[2]))
            mat = [[p[i] for p in passes] for i in ids]
            stab.append({"conjunto": name, "n": len(ids), "fleiss_kappa": round(am.fleiss(mat, labs), 4),
                         "pct_identicos_3": round(100 * np.mean([len(set(m)) == 1 for m in mat]), 2),
                         "n_empates_3_distintas": ties})

    # 5) confianza (puente de traducción y robertuito)
    for fname, label, col in (("nlptown_es_tass.csv", "nlptown_es (TASS completo)", "conf_estrella"),
                              ("nlptown_puente_en_tass_sub.csv", "nlptown_puente_en (submuestra)", "conf_estrella"),
                              ("via_a_tass.csv", "via_a robertuito (TASS completo)", "conf_polaridad")):
        rows = read(RAW / fname)
        if rows:
            c = np.array([float(r[col]) for r in rows if r.get(col)])
            conf.append({"sistema": label, "n": len(c), "confianza_media": round(float(c.mean()), 4),
                         "pct_por_debajo_0.5": round(100 * float(np.mean(c < 0.5)), 2)})

    # 6) 100 segmentos: Vía A frente a Vía B y estabilidad (sin anotación humana, #58); humanos solo si existen
    segment_agreement(kap, summary, stab)

    for rows, fn in ((summary, "metrics_summary.csv"), (mcn, "mcnemar.csv"), (kap, "kappa.csv"),
                     (stab, "estabilidad_via_b.csv"), (conf, "confianza.csv")):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(RES / fn, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            print(f"{fn}: {len(rows)} filas")


def read_annotation(path):
    """Lee un .xlsx de anotación: id -> (polaridad, emoción). Ignora filas incompletas (se cuentan)."""
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True).active
    out, missing = {}, 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        i, _, pol, emo = (list(row) + [None] * 4)[:4]
        if not i:
            continue
        if pol in POL and emo in EMO:
            out[i] = (pol, emo)
        else:
            missing += 1
    return out, missing


def segment_agreement(kap, summary, stab):
    va = read(RAW / "via_a_segmentos.csv")
    vb_p, pas_p, ties_p = via_b("segmentos", "sentiment", "NEU")
    vb_e, pas_e, ties_e = via_b("segmentos", "emotion", "Neutral")
    # Vía A frente a Vía B: se calcula siempre (decisión del investigador, #58: no hay anotación humana)
    for task, field_a, vb, passes, labs, ties in (("polaridad", "polaridad", vb_p, pas_p, POL, ties_p),
                                                   ("emocion", "emocion", vb_e, pas_e, EMO, ties_e)):
        a = by_id(va, field_a)
        ids = sorted(set(a) & set(vb))
        if ids:
            k, lo, hi = am.kappa_ci([a[i] for i in ids], [vb[i] for i in ids])
            kap.append({"conjunto": "segmentos_100", "tarea": task, "par": "via_a vs via_b", "tipo": "Cohen",
                        "n": len(ids), "kappa": round(k, 4), "ic95": f"{lo:.4f}–{hi:.4f}",
                        "pct_acuerdo": round(100 * np.mean([a[i] == vb[i] for i in ids]), 2)})
            if task == "polaridad":
                k, lo, hi = am.kappa_ci([a[i] for i in ids], [vb[i] for i in ids], weights="linear", ordinal=True)
                kap.append({"conjunto": "segmentos_100", "tarea": task, "par": "via_a vs via_b",
                            "tipo": "Cohen ponderado lineal", "n": len(ids), "kappa": round(k, 4),
                            "ic95": f"{lo:.4f}–{hi:.4f}"})
        if len(passes) == 3 and all(passes):
            ids = sorted(set(passes[0]) & set(passes[1]) & set(passes[2]))
            mat = [[p[i] for p in passes] for i in ids]
            stab.append({"conjunto": f"segmentos_100_{task}", "n": len(ids),
                         "fleiss_kappa": round(am.fleiss(mat, labs), 4),
                         "pct_identicos_3": round(100 * np.mean([len(set(m)) == 1 for m in mat]), 2),
                         "n_empates_3_distintas": ties})
    pa, pb_ = ANN / "anotacion_humana_A.xlsx", ANN / "anotacion_humana_B.xlsx"
    if not (pa.exists() and pb_.exists()):
        return
    A, ma = read_annotation(pa)
    B, mb = read_annotation(pb_)
    if not A or not B:
        return
    ids = sorted(set(A) & set(B))
    for k_, task in ((0, "polaridad"), (1, "emocion")):
        a, b = [A[i][k_] for i in ids], [B[i][k_] for i in ids]
        k, lo, hi = am.kappa_ci(a, b)
        kap.append({"conjunto": "segmentos_100", "tarea": task, "par": "humano A vs humano B", "tipo": "Cohen",
                    "n": len(ids), "kappa": round(k, 4), "ic95": f"{lo:.4f}–{hi:.4f}",
                    "nota": f"incompletas A={ma}, B={mb}"})
    gold_rows = read(ANN / "gold_adjudicado.csv")
    if not gold_rows:
        return
    for task, labels, vb in (("polaridad", POL, vb_p), ("emocion", EMO, vb_e)):
        gold = {r["id"]: r[task] for r in gold_rows}
        evaluate("segmentos_100", gold, {"via_a": by_id(va, task), "via_b": vb}, labels, task, summary)

if __name__ == "__main__":
    main()
