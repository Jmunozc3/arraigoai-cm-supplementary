"""5.5: latencia por etapa, VRAM, disponibilidad del servicio y coste (OPEX) de las dos vías.

Solo lee salidas ya guardadas (no llama a ninguna API):
  results/perf_log.csv                   tiempos de la Vía A en GPU (Colab: L4 en 5.1/5.4, T4 en 5.3) y del Mac
  results/5_4/raw/<config>/<id>/rep<k>.json   segundos, tokens y reintentos de cada ejecución del cuestionario
  results/5_1/raw/via_b/...              bloques de la Vía B del 5.1 (disponibilidad)
  config/precios_5_5.json                precios (USD) con su fuente y fecha
Salidas en results/5_5/:
  ejecuciones_5_4.csv      una fila por ejecución (A1–A3, B1–B4): s/min de entrevista, tokens, reintentos, coste
  tabla5_parcial.csv       por configuración: validez JSON, latencia (mediana, s/min), VRAM, coste por hora de entrevista
                           (vram_pico_gb_asr_torch = solo ASR/diarización vía torch; la del LLM con vLLM no se registra)
  latencia_etapas.csv      datos de la Figura 3 (s de proceso por minuto de medio, por etapa y dispositivo)
  disponibilidad.csv       reintentos por errores del servicio y archivos de error (5.1 y 5.4)
  figura3_latencia.png
La Vía B mide tiempo de pared desde el Mac e incluye las esperas por reintentos (503); se da también la
mediana solo de las ejecuciones sin reintentos.
"""
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

RES = Path("results")
OUT = RES / "5_5"
PRECIOS = json.loads(Path("config/precios_5_5.json").read_text(encoding="utf-8"))
ESC = PRECIOS["gemini"]["escenarios"]
ESC_INTRO, ESC_STD = "introductorio_hasta_2026-12-31", "estandar_desde_2027-01-01"
GPU_L4 = PRECIOS["gpu_usd_por_hora"]["L4"]
CONFIGS_B = ["B1", "B2", "B3", "B4"]


def perf_rows():
    with (RES / "perf_log.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def med(xs):
    return round(st.median(xs), 3) if xs else ""


def gem_cost(tin, tout, esc):
    p = ESC[esc]
    return tin / 1e6 * p["entrada_usd_por_M"] + tout / 1e6 * p["salida_usd_por_M"]


def calls(d, cfg):
    """Llamadas a Gemini de una ejecución del 5.4: lista de dicts con segundos, tokens y reintentos."""
    if cfg == "B1":
        return d["fase1_bloques"] + [d["fase2"]]
    if cfg == "B2":
        return [d["fase2"]]
    if cfg == "B3":
        return list(d["por_hablante"].values())
    if cfg == "B4":
        return [d["fase1_unica"], d["fase2"]]
    return []


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    perf = perf_rows()
    corpus = {c["id"]: c for c in json.loads((RES / "5_4/corpus_5_4.json").read_text(encoding="utf-8"))}

    # Tiempo en L4 por entrevista para transcripción, alineación y diarización de la Vía A (5.4).
    asr = defaultdict(dict)
    vram_asr = []
    for r in perf:
        if r["experimento"] == "5_4_via_a_asr" and r["etapa"] in ("asr_transcripcion", "asr_alineacion", "diarizacion"):
            asr[r["archivo"]][r["etapa"]] = float(r["segundos"])
            if r["vram_pico_mb"]:
                vram_asr.append(float(r["vram_pico_mb"]))
    asr_total = {i: sum(v.values()) for i, v in asr.items()}
    # El pico que registró nvidia-smi en Colab (5_5_vram) incluye el 90 % que reserva vLLM.
    vram_llm = {}
    for r in perf:
        if r["experimento"] == "5_5_vram" and r["etapa"] == "llm_local_fase2_v2":
            kv = dict(x.split("=", 1) for x in r["nota"].split(";") if "=" in x)
            vram_llm[r["archivo"].split(":")[0]] = round(float(kv["smi_pico_mb"]) / 1024, 2)

    # Costes por ejecución del cuestionario (5.4).
    ej = []
    for cfg_dir in sorted((RES / "5_4/raw").iterdir()):
        cfg = cfg_dir.name
        if cfg not in ("A1", "A2", "A3", *CONFIGS_B):
            continue
        for p in sorted(cfg_dir.glob("*/rep*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            eid = d["entrevista"]
            mins = corpus[eid]["duracion_usada_s"] / 60
            row = {"config": cfg, "entrevista": eid, "rep": d["rep"], "valido": d["valido"], "minutos": mins,
                   "modelo": d.get("modelo", "")}
            if cfg.startswith("A"):
                gpu_s = asr_total.get(eid, 0) + float(d["segundos"])
                row.update(seg_api=0.0, seg_gpu=round(gpu_s, 2), tokens_entrada=d["tokens_entrada"],
                           tokens_salida_mas_razonamiento=d["tokens_salida"], llamadas=0, reintentos=0)
            else:
                cs = calls(d, cfg)
                api_s = sum(float(c["segundos"]) for c in cs)
                gpu_s = asr_total.get(eid, 0) if cfg in ("B2", "B3") else 0.0  # B2/B3 usan la transcripción de la Vía A
                row.update(seg_api=round(api_s, 2), seg_gpu=round(gpu_s, 2),
                           tokens_entrada=sum(c["tokens_entrada"] or 0 for c in cs),
                           tokens_salida_mas_razonamiento=sum((c["tokens_salida"] or 0) + (c.get("tokens_razonamiento") or 0) for c in cs),
                           llamadas=len(cs), reintentos=sum(c.get("reintentos") or 0 for c in cs))
            # Pasamos ambos tiempos a segundos por minuto de entrevista y dejamos separados GPU y API.
            row["s_por_min"] = round((row["seg_api"] + row["seg_gpu"]) / mins, 3)
            k = 60 / mins  # Escala el dato de esta entrevista a una hora.
            gpu_cost = row["seg_gpu"] / 3600 * GPU_L4 * k
            for esc, tag in ((ESC_INTRO, "intro"), (ESC_STD, "std")):
                g = 0.0 if cfg.startswith("A") else gem_cost(row["tokens_entrada"], row["tokens_salida_mas_razonamiento"], esc) * k
                row[f"usd_hora_api_{tag}"] = round(g, 4)
            row["usd_hora_gpu_L4"] = round(gpu_cost, 4)
            ej.append(row)
    with (OUT / "ejecuciones_5_4.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ej[0]))
        w.writeheader()
        w.writerows(ej)

    # Resumen por configuración para la Tabla 5.
    val = {r["config"]: r for r in csv.DictReader((RES / "5_4/validez_json.csv").open(encoding="utf-8"))}
    t5 = []
    for cfg in ["A1", "A2", "A3", *CONFIGS_B]:
        rs = [r for r in ej if r["config"] == cfg]
        if not rs:
            continue
        sin_re = [r["s_por_min"] for r in rs if r["reintentos"] == 0]
        t5.append({
            "config": cfg, "n_ejecuciones": len(rs), "reps": ",".join(sorted({str(r["rep"]) for r in rs})),
            "validez_json_pct": val.get(cfg, {}).get("tasa_validez_pct", ""),
            "s_por_min_mediana": med([r["s_por_min"] for r in rs]),
            "s_por_min_mediana_sin_reintentos": med(sin_re), "n_sin_reintentos": len(sin_re),
            "parte_gpu_s_por_min_mediana": med([r["seg_gpu"] / r["minutos"] for r in rs]),
            "parte_api_s_por_min_mediana": med([r["seg_api"] / r["minutos"] for r in rs]),
            "vram_pico_gb_llm_nvidia_smi": vram_llm.get(cfg, ""),
            "vram_pico_gb_asr_torch": (round(max(vram_asr) / 1024, 2) if vram_asr and (cfg.startswith("A") or cfg in ("B2", "B3")) else 0.0),
            "tokens_entrada_mediana": med([r["tokens_entrada"] for r in rs]),
            "tokens_salida_razon_mediana": med([r["tokens_salida_mas_razonamiento"] for r in rs]),
            "usd_hora_intro_mediana": med([r["usd_hora_api_intro"] + r["usd_hora_gpu_L4"] for r in rs]),
            "usd_hora_std_mediana": med([r["usd_hora_api_std"] + r["usd_hora_gpu_L4"] for r in rs]),
            "usd_hora_gpu_L4_mediana": med([r["usd_hora_gpu_L4"] for r in rs]),
        })
    with (OUT / "tabla5_parcial.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t5[0]))
        w.writeheader()
        w.writerows(t5)

    # Datos de la Figura 3, en segundos por minuto de medio.
    et = []

    def add(via, etapa, disp, vals, fuente, nota=""):
        et.append({"via": via, "etapa": etapa, "dispositivo": disp, "n": len(vals),
                   "s_por_min_mediana": med(vals), "s_por_min_media": round(st.mean(vals), 3) if vals else "",
                   "fuente": fuente, "nota": nota})

    for etapa, nombre in (("asr_transcripcion", "Transcripción (WhisperX large-v3)"),
                          ("asr_alineacion", "Alineación (wav2vec 2.0)"), ("diarizacion", "Diarización (pyannote 3.1)")):
        v = [asr[i][etapa] / (corpus[i]["duracion_usada_s"] / 60) for i in asr if etapa in asr[i]]
        add("A", nombre, "NVIDIA L4 (Colab Pro)", v, "perf_log 5_4_via_a_asr")
    for cfg, nombre in (("A1", "Cuestionario LLM A1"), ("A2", "Cuestionario LLM A2"), ("A3", "Cuestionario LLM A3")):
        v = [(r["seg_gpu"] - asr_total[r["entrevista"]]) / r["minutos"] for r in ej if r["config"] == cfg]
        add("A", nombre, "NVIDIA L4 (Colab Pro), vLLM", v, "raw 5_4")
    # análisis facial: retinaface + ArcFace (configuración elegida en el 5.3) en las entrevistas de TV
    face = defaultdict(dict)
    for r in perf:
        if r["experimento"] == "5_3" and r["archivo"] not in ("ravdess", "actores_1-24") and r["duracion_audio_s"]:
            face[r["archivo"]][r["etapa"]] = (float(r["segundos"]), float(r["duracion_audio_s"]))
    v = []
    for vid, d in face.items():
        parts = [d[e] for e in ("caras_retinaface_deteccion", "caras_retinaface_emocion", "caras_retinaface_emb_ArcFace") if e in d]
        if len(parts) == 3:
            v.append(sum(p[0] for p in parts) / (parts[0][1] / 60))
    add("A", "Análisis facial (DeepFace: retinaface + emoción + ArcFace)", "Tesla T4 (Colab)", v, "perf_log 5_3",
        "GPU distinta de la del resto de la Vía A (#61)")
    v = [float(r["segundos"]) / (float(r["duracion_audio_s"]) / 60) for r in perf
         if r["experimento"] == "5_3" and r["etapa"] == "extraer_frames_1fps_480"]
    add("A", "Preprocesado (FFmpeg, fotogramas 1 fps)", "CPU Mac M3", v, "perf_log 5_3", "medido en CPU, no en la instancia GPU")
    # mediciones de Colab del 5.5 (scripts/medir_gpu_5_5.py), si ya están en perf_log
    v = [float(r["segundos"]) / (float(r["duracion_audio_s"]) / 60) for r in perf
         if r["experimento"] == "5_5_preproceso" and r["etapa"] == "extraer_frames_1fps_480"]
    if v:
        disp_cpu = next(r["dispositivo"] for r in perf if r["experimento"] == "5_5_preproceso")
        add("A", "Preprocesado (FFmpeg, fotogramas 1 fps)", disp_cpu, v, "perf_log 5_5_preproceso", "CPU de la instancia Colab")
    v = [float(r["segundos"]) / (float(r["duracion_audio_s"]) / 60) for r in perf
         if r["experimento"] == "5_5_texto" and r["etapa"] == "robertuito_sent_emo"]
    disp_t = next((r["dispositivo"] for r in perf if r["experimento"] == "5_5_texto"), "—").replace("gpu:NVIDIA L4", "NVIDIA L4 (Colab Pro)")
    add("A", "Análisis textual (robertuito)", disp_t, v, "perf_log 5_5_texto" if v else "—",
        "" if v else "pendiente de la medición en Colab (colab/arraigo_5_5_gpu.ipynb)")
    for cfg, keys in (("B1", ("fase1_bloques",)), ("B4", ("fase1_unica",))):
        v1, v2 = [], []
        for p in sorted((RES / "5_4/raw" / cfg).glob("*/rep*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            mins = corpus[d["entrevista"]]["duracion_usada_s"] / 60
            f1 = d[keys[0]] if isinstance(d[keys[0]], list) else [d[keys[0]]]
            v1.append(sum(float(c["segundos"]) for c in f1) / mins)
            v2.append(float(d["fase2"]["segundos"]) / mins)
        add("B", f"Fase 1 {cfg} (audio → transcripción y afecto)", "API gemini-3.6-flash", v1, "raw 5_4", "incluye esperas por reintentos")
        add("B", f"Fase 2 {cfg} (cuestionario)", "API gemini-3.6-flash", v2, "raw 5_4", "incluye esperas por reintentos")
    with (OUT / "latencia_etapas.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(et[0]))
        w.writeheader()
        w.writerows(et)

    # Disponibilidad del servicio a partir de las llamadas registradas.
    disp = []
    for cfg in CONFIGS_B:
        cs = [c for p in sorted((RES / "5_4/raw" / cfg).glob("*/rep*.json"))
              for c in calls(json.loads(p.read_text(encoding="utf-8")), cfg)]
        disp.append({"experimento": f"5.4 {cfg}", "modelo": "gemini-3.6-flash", "llamadas_validas": len(cs),
                     "llamadas_con_reintento": sum(1 for c in cs if c.get("reintentos")),
                     "reintentos_totales": sum(c.get("reintentos") or 0 for c in cs),
                     "ejecuciones_archivadas_por_error_servicio": len(list((RES / "5_4/raw/intentos_error_servicio").glob(f"{cfg}/*/*.json")))  # corregido 22-11 (#77): antes contaba carpetas
                     if (RES / "5_4/raw/intentos_error_servicio").exists() else 0})
    bl = []
    for p in sorted((RES / "5_1/raw/via_b/run1").glob("callhome_spa_*.json")):
        if "parcial" in p.name:
            continue
        bl += json.loads(p.read_text(encoding="utf-8"))["meta"]["bloques"]
    fails = RES / "5_1/raw/via_b/intentos_fallidos"
    disp.append({"experimento": "5.1 CALLHOME run1", "modelo": "gemini-3.8-flash", "llamadas_validas": len(bl),
                 "llamadas_con_reintento": sum(1 for b in bl if b.get("reintentos")),
                 "reintentos_totales": sum(b.get("reintentos") or 0 for b in bl),
                 "ejecuciones_archivadas_por_error_servicio": len([p for p in fails.glob("callhome_spa_*_servicio*") if p.is_file()]),
                 "ejecuciones_archivadas_fallo_modelo": len([p for p in fails.glob("callhome_spa_*_intento*") if p.is_file()])})
    keys = sorted({k for r in disp for k in r}, key=lambda k: list(disp[-1]).index(k) if k in disp[-1] else 99)
    with (OUT / "disponibilidad.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(disp)

    # Figura 3.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in et if r["n"]]
    fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(rows) + 1.2))
    col = {"A": "#2a6f97", "B": "#c9772b"}
    ys = range(len(rows))[::-1]
    ax.barh(list(ys), [r["s_por_min_mediana"] for r in rows], color=[col[r["via"]] for r in rows], height=0.6)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{r['etapa']} · {r['dispositivo']}" for r in rows], fontsize=7)
    for y, r in zip(ys, rows):
        ax.text(r["s_por_min_mediana"], y, f" {r['s_por_min_mediana']:.2f}", va="center", fontsize=7)
    ax.set_xlabel("Processing seconds per minute of media (median)")
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col["A"], label="Path A (GPU / local)"), Patch(color=col["B"], label="Path B (API)")],
              fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figura3_latencia.png", dpi=200, bbox_inches="tight")

    for name in ("tabla5_parcial.csv", "latencia_etapas.csv", "disponibilidad.csv"):
        print(f"\n== {name}")
        print((OUT / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
