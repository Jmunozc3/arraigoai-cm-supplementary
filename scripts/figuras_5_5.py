"""Figuras del informe del 5.5 a partir de results/5_5/tabla5_parcial.csv, results/5_4/metrics_summary.csv,
results/5_5/raw_gpu/vram_*.json y los logs de vLLM de Colab -> results/5_5/figuras/"""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R5 = Path("results/5_5"); OUT = R5 / "figuras"; OUT.mkdir(exist_ok=True)
CFG = ["A1", "A2", "A3", "B1", "B2", "B3", "B4"]
NOMBRE = {"A1": "A1 · Llama", "A2": "A2 · Mistral", "A3": "A3 · Llama sin restricción", "B1": "B1 · Gemini, audio",
          "B2": "B2 · Gemini, transcripción", "B3": "B3 · script 3 (TFG)", "B4": "B4 · Gemini, llamada única"}
AZUL, NARANJA, AZUL_CLARO = "#2a78d6", "#eb6834", "#a9c9f0"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
col = lambda c: AZUL if c.startswith("A") else NARANJA
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
T5 = {r["config"]: r for r in csv.DictReader(open(R5 / "tabla5_parcial.csv", encoding="utf-8"))}
M4 = {r["config"]: r for r in csv.DictReader(open("results/5_4/metrics_summary.csv", encoding="utf-8"))}
ys = list(range(len(CFG)))[::-1]


def ejes(ax, eje="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.grid(axis=eje, color=GRID, lw=0.8); ax.set_axisbelow(True)


# --- Figura A: latencia total por configuración, partida en GPU y API
fig, ax = plt.subplots(figsize=(9, 3.6))
for y, c in zip(ys, CFG):
    g, a = float(T5[c]["parte_gpu_s_por_min_mediana"]), float(T5[c]["parte_api_s_por_min_mediana"])
    if g > 0:
        ax.barh(y, g - 0.04, height=0.55, color=AZUL)
    if a > 0:
        ax.barh(y, a - 0.04, left=g + 0.04, height=0.55, color=NARANJA)
    ax.text(g + a + 0.15, y, f"{float(T5[c]['s_por_min_mediana']):.1f} s".replace(".", ","), va="center", fontsize=9)
ax.set_yticks(ys); ax.set_yticklabels([NOMBRE[c] for c in CFG]); ejes(ax); ax.set_xlim(0, 11)
ax.set_xlabel("Segundos de proceso por minuto de entrevista (mediana)")
ax.legend(handles=[Patch(color=AZUL, label="Cómputo en GPU (NVIDIA L4)"), Patch(color=NARANJA, label="Llamadas a la API de Gemini")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
fig.text(0.01, -0.02, "Vía A: transcripción + alineación + diarización + LLM. B2 y B3 reutilizan el ASR de la Vía A. "
         "La API incluye las esperas por reintentos. Barras: medianas por etapa; cifra: mediana del total por entrevista.", fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig(OUT / "figA_latencia_total.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --- Figura B: coste por hora de entrevista (tarifa actual y estándar 2027)
fig, ax = plt.subplots(figsize=(9, 3.6))
for y, c in zip(ys, CFG):
    i, s = float(T5[c]["usd_hora_intro_mediana"]), float(T5[c]["usd_hora_std_mediana"])
    ax.plot([i, s], [y, y], color=col(c), lw=2, alpha=0.35, solid_capstyle="round")
    ax.plot(i, y, "o", ms=8, color=col(c), mec="white", mew=2)
    if s > i + 0.005:
        ax.plot(s, y, "D", ms=7, color="white", mec=col(c), mew=2)
        ax.text(s + 0.03, y, f"{i:.2f} → {s:.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK2)
    else:
        ax.text(i + 0.03, y, f"{i:.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK2)
ax.set_yticks(ys); ax.set_yticklabels([NOMBRE[c] for c in CFG]); ejes(ax); ax.set_xlim(0, 1.25)
ax.set_xlabel("USD por hora de entrevista (mediana)")
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, mec="white", ms=8, label="Tarifa actual (hasta 31-12-2026)"),
                   Line2D([], [], marker="D", ls="", color="white", mec=INK2, mew=2, ms=7, label="Tarifa estándar de Gemini (2027)")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
fig.text(0.01, -0.02, "Vía A: solo segundos de GPU a 0,7068 USD/h (g2-standard-4, precio público de Google Cloud). "
         "Vía B: tokens de entrada y salida (incl. razonamiento) más la GPU del ASR en B2/B3.", fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig(OUT / "figB_coste.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --- Figura C: memoria de GPU del LLM (pesos frente a la reserva de vLLM)
pesos = {}
for f, m in (("log_vram_A1A3_colab.txt", "Llama-3.1-8B"), ("log_vram_A2_colab.txt", "Mistral-7B")):
    pesos[m] = float(re.search(r"Model loading took ([\d.]+) GiB", (R5 / f).read_text(encoding="utf-8")).group(1))
pico = {"Llama-3.1-8B": json.loads((R5 / "raw_gpu/vram_A1.json").read_text())["smi_pico_mb"] / 1024,
        "Mistral-7B": json.loads((R5 / "raw_gpu/vram_A2.json").read_text())["smi_pico_mb"] / 1024}
total = json.loads((R5 / "raw_gpu/vram_A1.json").read_text())["smi_total_mb"] / 1024
fig, ax = plt.subplots(figsize=(9, 2.4))
for y, m in zip([1, 0], ["Llama-3.1-8B", "Mistral-7B"]):
    ax.barh(y, pesos[m] - 0.05, height=0.5, color=AZUL)
    ax.barh(y, pico[m] - pesos[m] - 0.05, left=pesos[m] + 0.05, height=0.5, color=AZUL_CLARO)
    ax.text(pesos[m] / 2, y, f"pesos {pesos[m]:.1f} GiB".replace(".", ","), va="center", ha="center", fontsize=9, color="white")
    ax.text(pico[m] - 0.2, y, f"pico {pico[m]:.1f}".replace(".", ","), va="center", ha="right", fontsize=9, color=INK)
ax.axvline(total, color=INK2, lw=1, ls="--"); ax.text(total - 0.2, 1.45, f"L4: {total:.1f} GiB".replace(".", ","), ha="right", fontsize=8.5, color=INK2)
ax.set_yticks([1, 0]); ax.set_yticklabels(["Llama-3.1-8B (A1, A3)", "Mistral-7B (A2)"]); ejes(ax); ax.set_xlim(0, 26)
ax.set_ylim(-0.5, 1.7); ax.set_xlabel("GiB de memoria de GPU (nvidia-smi)")
ax.legend(handles=[Patch(color=AZUL, label="Pesos del modelo (bf16)"), Patch(color=AZUL_CLARO, label="Caché KV reservada por vLLM (90 % de la GPU)")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "figC_vram.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --- Figura D: calidad frente a coste (especificidad del 5.4 vs USD/h)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
off = {"A1": (8, -12), "A2": (8, 4), "A3": (8, -4), "B1": (-10, -14), "B2": (8, 4), "B3": (8, -12), "B4": (8, 2)}
for c in CFG:
    x, y = float(T5[c]["usd_hora_intro_mediana"]), 100 * float(M4[c]["especificidad"])
    ax.plot(x, y, "o", ms=10, color=col(c), mec="white", mew=2)
    ax.annotate(NOMBRE[c], (x, y), xytext=off[c], textcoords="offset points", fontsize=8.5, color=INK,
                ha="right" if off[c][0] < 0 else "left")
ejes(ax, "both"); ax.spines["left"].set_visible(True); ax.set_xlim(0, 0.62); ax.set_ylim(60, 100)
ax.set_xlabel("Coste: USD por hora de entrevista (tarifa actual)"); ax.set_ylabel("Especificidad (%): no inventa respuestas")
ax.legend(handles=[Patch(color=AZUL, label="Vía A (LLM local)"), Patch(color=NARANJA, label="Vía B (Gemini)")],
          loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "figD_calidad_coste.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("figuras ->", OUT)
