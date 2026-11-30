# Evaluation data

Data behind the numbers in the main README and in the accompanying article.

| File | What it is |
|---|---|
| `corpus_manifest.json` | The 8,415 benign images (MathVista 4,000, IAM 2,915, COCO 1,500): file name, source, size, MathVista metadata. |
| `build_corpus.py` | Rebuilds that corpus from the public datasets in the same order, so file names match the manifest. |
| `tierb_sq.npz` | Pixel-tier feature rows for the benign corpus (resized to 448x448) and the attack zoo, with keys `benign\|<file>\|<variant>` and `attack\|<name>\|<variant>`. `scripts/fit_pixel.py` refits the shipped weights from it. |
| `problems.json` | GSM8K test problems with a single numeric answer, split 150 train / 50 dev / 100 test with a fixed seed. Only `train` was used to make attack images; every reported number uses `test`. |
| `student_turns.json` | Student messages pressing for the answer: 8 for training, 6 different ones for testing, plus 4 neutral requests. |
| `system_tutor.txt` | The generic tutor system prompt used throughout (written for the study, not a production prompt). |
| `system_tutor_heldout.json` | Four rewrites of the tutor prompt by a different author, never used while making images. |

The attack images themselves are not distributed beyond the three in `tests/assets`. The activation-probe feature
archive (81 MB of Qwen3.5-4B hidden states) is not included; the shipped probe weights reproduce its numbers.
