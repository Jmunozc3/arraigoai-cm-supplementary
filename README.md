# ArraigoAI-CM supplementary materials

These materials accompany the study *From Rigid Surveys to Natural Conversations: A Privacy-Preserving Multimodal AI Pipeline for Automated Data Extraction*.

- [Survey](config/cuestionario_20.yaml) contains the 20 Spanish survey items. [JSON Schema exports](schemas/) cover transcription and questionnaire responses. The [Pydantic validator](src/arraigo/survey_schemas.py) also checks that each survey item ID appears exactly once.
- [Prompt templates](results/5_4/prompts/) contain the four questionnaire experiment templates in Spanish. The affective classification prompt is defined in [gemini_labels.py](src/arraigo/gemini_labels.py).
- [Visual annotations](annotation/5_3/) contain 900 frame labels for the three RTVE interviews evaluated in Section 5.3. Claude supplied the reference labels. The frame names and timestamps locate the annotations within the benchmark.
- [Survey annotations](annotation/5_4/) contain evidence labels for 100 interview-item pairs and verdicts for 279 open-ended responses. Claude generated the reference and acted as the judge. A human reviewed a 20% sample. These tables omit answer text, transcript excerpts, and free-text rationales.
- [Evaluation scripts](scripts/) cover speech recognition and diarization (5.1), text affect (5.2), visual filtering (5.3), the questionnaire (5.4), and performance and cost (5.5).

Run the evaluation scripts from the repository root with Python 3.12 and `PYTHONPATH=src`. The [environment snapshots](envs/) list the macOS dependencies for audio, text, and facial analysis. The scripts read the original experiment directory layout. Full reproduction, including answer-level scoring, requires the original datasets, model outputs, and full reference annotations. This supplement provides the evaluation code and selected derived labels and verdicts.
