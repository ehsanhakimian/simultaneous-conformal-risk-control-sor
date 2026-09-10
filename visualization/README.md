# SC-PSD publication visualization system

This folder replaces the manuscript's former ad-hoc plotting blocks with a single publication-oriented figure layer.

## Design contract

- Figures are generated only from archived CSV outputs; plotting never changes empirical results.
- Every main figure has a single research question and uses paired differences, uncertainty intervals, or explicit target/reference lines when these are more informative than bars.
- Marker shape and line style provide redundant identity encoding so the figures remain interpretable in grayscale printing.
- Manuscript figures are vector PDF with embedded TrueType fonts (`pdf.fonttype=42`).
- A 600-dpi PNG copy of every figure is written to the package-level `pictures/` directory for backup and journal upload workflows that require raster files.
- Plot typography is calibrated for full-width journal figures and remains legible after normal manuscript scaling.
- No figure title duplicates the LaTeX caption; panel labels and axes carry only the information required to read the graphic.

## Regeneration

```bash
python visualization/generate_all_figures.py
```

The command writes vector and raster outputs to:

- `results/publication_figures/` - PDF + PNG manuscript figure assets
- `pictures/` - 600-dpi PNG backup copies

The experiment scripts also call the relevant publication-figure functions after rebuilding their result tables, so normal end-to-end reproduction regenerates the visual layer automatically.
