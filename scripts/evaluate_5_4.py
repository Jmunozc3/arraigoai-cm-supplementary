"""Métricas del 5.4 a partir de results/5_4/raw/<config>/<entrevista>/rep<k>.json.

Sin ground truth (siempre):
  json_failures.csv     una fila por ejecución no válida, con el tipo de fallo
  validez_json.csv      % de ejecuciones válidas por configuración y desglose de fallos (fila "Tasa de validez JSON")
  consistencia.csv      por configuración: % de ítems con el mismo tipo_evidencia en todas las repeticiones y solo rep1-rep2
Con ground truth (annotation/5_4/gold_adjudicado.csv: entrevista,item_id,respuesta_gold,tipo_evidencia):
  metrics_per_interview.csv, metrics_summary.csv (IC 95 % bootstrap sobre entrevistas), confusion_tipo_<config>.csv
  - explícitas: exactitud (categóricas: igualdad tras normalizar; libres: veredicto del juez en
    annotation/5_4/juez_libre.csv)
  - inferidas: % de inferencias válidas (misma regla de acierto)
  - no mencionadas: especificidad (predice no_mencionado); alucinación = 1 - especificidad
Con las dos anotaciones (ground_truth_anotador_A/B.xlsx): kappa A-B sobre tipo_evidencia.
"""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RES = Path("results/5_4")
RAW = RES / "raw"
ANN = Path("annotation/5_4")
CONFIGS = ["A1", "A2", "A3", "B1", "B2", "B3", "B4"]
TIPOS = ["explicito", "inferido", "no_mencionado"]
SEED = 20261030


def runs():
    for cfg in CONFIGS:
        for p in sorted((RAW / cfg).glob("*/rep*.json")):
            yield cfg, json.loads(p.read_text(encoding="utf-8"))


def interviewee_answers(r):
    """B3 devuelve un JSON por hablante: se toma el hablante con más palabras transcritas (la persona entrevistada)."""
    if r.get("config") != "B3":
        return r.get("respuestas")
    # Corregido el 2026-11-22 (#77): antes contaba las palabras de la RESPUESTA de Gemini (rec["texto"]), no las de la
    # transcripción del hablante en la caché de la Vía A, como dice este docstring.
    segs = json.loads((RAW / "via_a_asr" / f"{r['entrevista']}.json").read_text(encoding="utf-8"))["segments"]
    palabras = Counter()
    for s in segs:
        palabras[s.get("speaker", "SPEAKER_??")] += len((s.get("text") or "").split())
    best = None
    for spk, rec in (r.get("por_hablante") or {}).items():
        n = palabras.get(spk, 0)
        if rec.get("valido") and (best is None or n > best[0]):
            best = (n, rec.get("respuestas"))
    return best[1] if best else None


def norm(s):
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(si|yes)\b", "si", s)
    return re.sub(r"\s+", " ", s).strip()


def write(rows, name):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RES / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} filas")


def validity(all_runs):
    fails, summ = [], []
    by = defaultdict(list)
    for cfg, r in all_runs:
        by[cfg].append(r)
        if not r.get("valido"):
            fails.append({"config": cfg, "entrevista": r.get("entrevista"), "rep": r.get("rep"),
                          "tipo_fallo": r.get("tipo_fallo")})
    for cfg in CONFIGS:
        rs = by.get(cfg)
        if not rs:
            continue
        c = Counter((r.get("tipo_fallo") or "").split(":")[-1] for r in rs if not r.get("valido"))
        summ.append({"config": cfg, "ejecuciones": len(rs), "validas": sum(bool(r.get("valido")) for r in rs),
                     "tasa_validez_pct": round(100 * np.mean([bool(r.get("valido")) for r in rs]), 1),
                     **{f"fallos_{k}": v for k, v in sorted(c.items())}})
    write(fails, "json_failures.csv")
    write(summ, "validez_json.csv")
    return by


def consistency(by):
    """% de ítems con el mismo tipo_evidencia (y la misma respuesta normalizada) entre repeticiones.
    Dos medidas: con TODAS las repeticiones disponibles (más estricta cuantas más haya) y solo con rep1 frente a
    rep2, que compara todas las configuraciones en igualdad mientras la Vía B no tenga las 3."""
    rows = []
    for cfg, rs in by.items():
        per = defaultdict(dict)
        for r in rs:
            ans = interviewee_answers(r)
            if ans:
                per[r["entrevista"]][int(r.get("rep", 0))] = {int(k): v for k, v in ans.items()}

        def medir(reps_de):
            same_t = same_a = n = 0
            for eid, reps in per.items():
                reps = reps_de(reps)
                if len(reps) < 2:
                    continue
                for i in range(1, 21):
                    ts = [x[i]["tipo_evidencia"] for x in reps if i in x]
                    if len(ts) == len(reps):
                        n += 1
                        same_t += len(set(ts)) == 1
                        same_a += len({norm(x[i]["respuesta"]) for x in reps}) == 1
            return same_t, same_a, n
        st, sa, n = medir(lambda r: list(r.values()))
        st2, _, n2 = medir(lambda r: [r[k] for k in (1, 2) if k in r] if 1 in r and 2 in r else [])
        if n:
            nrep = sorted({len(r) for r in per.values() if len(r) >= 2})
            rows.append({"config": cfg, "items_comparados": n, "repeticiones": "/".join(map(str, nrep)),
                         "pct_mismo_tipo": round(100 * st / n, 1),
                         "pct_misma_respuesta_normalizada": round(100 * sa / n, 1),
                         "items_rep1_rep2": n2, "pct_mismo_tipo_rep1_rep2": round(100 * st2 / n2, 1) if n2 else ""})
    write(rows, "consistencia.csv")


def annotator_kappa():
    from openpyxl import load_workbook
    from sklearn.metrics import cohen_kappa_score
    pa, pb = ANN / "ground_truth_anotador_A.xlsx", ANN / "ground_truth_anotador_B.xlsx"
    if not (pa.exists() and pb.exists()):
        return
    def read(p):
        out = {}
        for ws in load_workbook(p, read_only=True).worksheets:
            for row in ws.iter_rows(min_row=2, values_only=True):
                if row and row[0] and row[3] in TIPOS:
                    out[(ws.title, int(row[0]))] = row[3]
        return out
    A, B = read(pa), read(pb)
    keys = sorted(set(A) & set(B))
    if keys:
        write([{"par": "anotador A vs B", "n": len(keys),
                "kappa_tipo_evidencia": round(cohen_kappa_score([A[k] for k in keys], [B[k] for k in keys]), 4),
                "acuerdo_pct": round(100 * np.mean([A[k] == B[k] for k in keys]), 1)}], "kappa_anotadores.csv")


NUM_PAL = {"un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
           "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "veinte": 20,
           "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}


def _nucleo(s):
    """Núcleo de una respuesta categórica (#79): el primer número (cifra o palabra) si lo hay; si no, el primer sí/no;
    si no, el texto normalizado completo."""
    toks = norm(s).split()
    for t in toks:
        if t.isdigit():
            return ("num", int(t))
        if t in NUM_PAL:
            return ("num", NUM_PAL[t])
    for t in toks:
        if t in ("si", "no"):
            return ("sn", t)
    return ("txt", " ".join(toks))


def cat_match(pred, gold, item=None):
    """Ítems categóricos (#79): acierto si coincide el núcleo. Antes se exigía igualdad del texto normalizado completo,
    así que "Sí, tiene una tía en Madrid" contaba como fallo frente a "Sí".
    Edad (ítem 2): se acepta ±1 año (decisión del investigador 2026-11-22, #80): restar años y usar la fecha exacta son
    dos cálculos defendibles."""
    p, g = _nucleo(pred), _nucleo(gold)
    if item == 2 and p[0] == g[0] == "num":
        return abs(p[1] - g[1]) <= 1
    return p == g


def accuracy(by):
    gold_path = ANN / "gold_adjudicado.csv"
    if not gold_path.exists():
        print("Sin gold_adjudicado.csv: se omiten las métricas de exactitud (ground truth pendiente).")
        return
    from arraigo.survey_schemas import load_questions
    cat = {q["id"] for q in load_questions() if q["tipo_respuesta"] == "categorica"}
    gold = {(r["entrevista"], int(r["item_id"])): r for r in csv.DictReader(gold_path.open(encoding="utf-8"))}
    judge = {}
    jp = ANN / "juez_libre.csv"
    if jp.exists():
        judge = {(r["config"], r["entrevista"], int(r["rep"]), int(r["item_id"])): r["veredicto"] == "correcto"
                 for r in csv.DictReader(jp.open(encoding="utf-8"))}
    per_int, conf = [], defaultdict(Counter)
    for cfg, rs in by.items():
        acc = defaultdict(lambda: defaultdict(list))
        for r in rs:
            ans = interviewee_answers(r)
            if not ans:
                continue
            ans = {int(k): v for k, v in ans.items()}
            for (eid, i), g in gold.items():
                if eid != r["entrevista"] or i not in ans:
                    continue
                p = ans[i]
                conf[cfg][(g["tipo_evidencia"], p["tipo_evidencia"])] += 1
                if g["tipo_evidencia"] == "no_mencionado":
                    acc[eid]["especificidad"].append(p["tipo_evidencia"] == "no_mencionado")
                    continue
                if p["tipo_evidencia"] == "no_mencionado":
                    ok = False
                elif i in cat:
                    ok = cat_match(p["respuesta"], g["respuesta_gold"], i)
                else:
                    ok = judge.get((cfg, eid, r["rep"], i))
                if ok is None:
                    continue  # ítem libre sin veredicto del juez todavía
                acc[eid]["exactitud_explicitas" if g["tipo_evidencia"] == "explicito" else "inferencias_validas"].append(ok)
        for eid, d in acc.items():
            per_int.append({"config": cfg, "entrevista": eid,
                            **{k: round(float(np.mean(v)), 4) for k, v in d.items()},
                            **{f"n_{k}": len(v) for k, v in d.items()}})
    write(per_int, "metrics_per_interview.csv")
    summ = []
    rng = np.random.default_rng(SEED)
    for cfg in CONFIGS:
        rows = [r for r in per_int if r["config"] == cfg]
        if not rows:
            continue
        # Cada entrevista aporta una tasa por métrica y es la unidad de remuestreo del intervalo.
        out = {"config": cfg, "n_entrevistas": len(rows)}
        for m in ("exactitud_explicitas", "inferencias_validas", "especificidad"):
            v = np.array([r[m] for r in rows if m in r])
            if len(v):
                bs = [np.mean(rng.choice(v, len(v))) for _ in range(1000)]
                out[m] = round(float(v.mean()), 4)
                out[f"{m}_ic95"] = f"{np.percentile(bs, 2.5):.4f}–{np.percentile(bs, 97.5):.4f}"
        if "especificidad" in out:
            out["tasa_alucinacion"] = round(1 - out["especificidad"], 4)
        summ.append(out)
        with open(RES / f"confusion_tipo_{cfg}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gold \\ pred"] + TIPOS)
            for g in TIPOS:
                w.writerow([g] + [conf[cfg][(g, p)] for p in TIPOS])
    write(summ, "metrics_summary.csv")


def main():
    all_runs = list(runs())
    if not all_runs:
        print("No hay ejecuciones en results/5_4/raw/ todavía.")
        return
    by = validity(all_runs)
    consistency(by)
    annotator_kappa()
    accuracy(by)


if __name__ == "__main__":
    main()
