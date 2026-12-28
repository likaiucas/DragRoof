# Independent re-annotation of 50 ObliCity images

[Full ObliCity dataset on ScienceDB](https://www.scidb.cn/s/JjIvyu) · [Results by subset](results/summary.csv) · [Per-building results](results/pairs.csv) · [Threshold analysis](results/bands.csv)

A second annotator independently translated the fixed roof outlines without seeing the archived footprints. The experiment measures how reproducible these translations are on assessable buildings. The archived annotations are a reference for comparison. The study does not measure agreement on roof outlines or historical agreement before adjudication.

## Reproduce the results

From the repository root, run:

```bash
python -m pip install -r experiments/reannotation/requirements.txt
python experiments/reannotation/reproduce.py
```

The script checks image and building IDs, review decisions and fixed roof coordinates. It checks SHA-256 hashes for images present on disk and writes tables under `recomputed/`. The original summaries remain in `results/`. No model weights or GPU are needed.

To inspect the polygons, download or clone the repository and open [index.html](index.html) locally. Keep `images/` next to the viewer. The Chinese interface groups cases by offset discrepancy, footprint overlap and review status.

## Sample and files

The sample was drawn without replacement from the test set using Python's random generator with seed 20261224. Each stratum was sorted by image ID before sampling, in the order shown below. The combined list was then shuffled. [manifest.csv](manifest.csv) records the exact selection and original filenames.

| Source | Images | Buildings | Paired | Median difference (px) | Mean footprint IoU | Above 10 px |
|---|---:|---:|---:|---:|---:|---:|
| Shanghai | 18 | 1,421 | 1,119 | 5.00 | 0.672 | 136 |
| Xi'an | 9 | 541 | 364 | 3.52 | 0.774 | 45 |
| UAV | 17 | 442 | 210 | 5.37 | 0.884 | 55 |
| IRSAMap | 6 | 451 | 387 | 4.12 | 0.773 | 13 |
| **Total** | **50** | **2,855** | **2,080** | **4.59** | **0.730** | **249** |

- `images/` contains the 50 original image files.
- `blind/` contains the initial roof prompts, empty review form and annotation instructions. For a new blind study, share only this directory and the images. Initial footprints coincide with roofs.
- `reference.json` contains the archived roof and footprint polygons and offsets. Unused metadata fields are omitted.
- `repeat/annotations.json` and `repeat/review.csv` contain the independent submissions and review decisions. The annotator identifier has been removed. Join records by image and annotation ID.
- `results/pairs.csv` retains all 2,855 records. Unresolved rows have blank comparison metrics. Image-level coverage is in [images.csv](results/images.csv).

## Interpretation

Of 2,855 buildings, 1,929 were confirmed, 151 uncertain and 775 unresolved. The first two groups yielded 2,080 comparisons across 46 images. Four images had no assessable buildings. Assessability varies by source, particularly for UAV imagery.

For each pair, the script computes the Euclidean difference between the two stored vectors in original-image pixels and the continuous-area IoU of unclipped footprint polygons. It repairs invalid geometry in memory for 21 pairs. The files retain the submitted coordinates.

The initial acceptance criteria were discrepancy below 5 pixels and footprint IoU above 0.85. Both criteria held for 574 pairs (27.6%). At escalation thresholds of 5, 10 and 15 pixels, respectively, 914, 249 and 91 pairs exceeded the cutoff. These are single-pass comparisons before joint review.

The image and label terms are those of the source dataset. The repository's software license applies to the code.
