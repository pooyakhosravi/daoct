# Public Release Status

## Completed for v1.0.0 Public Release

- [x] Preserve exact 24-file V14 challenge submission byte-for-byte in `submission/` with SHA-256 manifest verification (`tools/verify_submission.py`).
- [x] Document SOLAR architecture, training stages, inference, local benchmarks, and limitations (`README.md`, `docs/METHOD.md`).
- [x] Publish BSD 2-Clause license with confirmed authors and `CITATION.cff`.
- [x] Record official MICCAI 2026 DA-OCT Challenge hidden-test scores separately from retrospective local AI-READI v3 benchmarks.
- [x] Host trained checkpoints (`model.pt`, `model_meta.json`, `unet_maestro2_anchor.pth`) publicly on Hugging Face (`wusmai/daoct_retinal_seg_pooyak-weights`).
- [x] Provide tested local dependency pins (`requirements.txt`), verified RTX 4090 runtime notes (`docs/ENVIRONMENT.md`), and CPU synthetic smoke tests (`tools/smoke_model.py`).
- [x] Include a zero-PHI synthetic B-scan generator (`examples/generate_synthetic_demo.py`) for immediate input/output verification.
- [x] Align contributor and coding-agent guide (`AGENTS.md`) with the public release.

## Governance Boundaries

- Do not commit patient OCT scans, masks, DICOM metadata, or organizer-provided hidden-test plots to this repository.
- Preprint link and archived Zenodo DOI will be added upon posting/acceptance.
- MONAI Model Zoo / PyPI packaging remains optional future work.
