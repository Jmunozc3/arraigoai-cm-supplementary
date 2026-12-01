# ArraigoAI-CM supplementary materials

These materials accompany the study *From Rigid Surveys to Natural Conversations: A Privacy-Preserving Multimodal AI Pipeline for Automated Data Extraction*.

- [Survey](config/cuestionario_20.yaml) contains the 20 Spanish survey items. [JSON Schema exports](schemas/) cover transcription and questionnaire responses. The [Pydantic validator](src/arraigo/survey_schemas.py) also checks that each survey item ID appears exactly once.
- [Visual annotations](annotation/5_3/) contain Claude's labels, filenames, and timestamps for 900 sampled frames across three RTVE interviews. Section 5.3 and Table 8 report results for 893 frames after excluding seven frames used as identity references.
- [Survey annotations](annotation/5_4/) contain evidence labels for 100 interview-item pairs and verdicts for 279 open-ended responses. Claude generated the reference labels and judged the open-ended responses. A human reviewed a 20% sample of the reference annotations.
- [Evaluation scripts](scripts/) cover speech recognition and diarization (5.1), text affect (5.2), visual filtering (5.3), the questionnaire (5.4), and performance and cost (5.5).
- [Environment snapshots](envs/) list the local macOS dependencies for offline evaluation and analysis of audio, text, and faces. The GPU experiments described in Section 4.2 ran in Linux sessions on Google Colab Pro using NVIDIA L4 and Tesla T4 GPUs.

The evaluation scripts read saved outputs. To run model inference, supply a separate JSON file via `ARRAIGO_INSTRUCTIONS_FILE`. See [the configuration module](src/arraigo/instructions.py) and its callers for the expected keys.
