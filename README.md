# Projekt 3: Metropolis uzorkovanje duljine readova i stope pogrešaka

| Datoteka | Sadržaj |
|---|---|
| `mcmc.py` | vlastita implementacija: Metropolis (vektoriziran po lancima), ciljna gustoća na mreži, ACF, ESS, (split) Gelman-Rubin R̂, TV udaljenost |
| `01_alignment.ipynb` | minimap2 (`map-ont`, `map-pb`; usporedba s `map-hifi`), filtriranje, izračun (L, e) |
| `02_target_kde.ipynb` | 2D histogrami, izbor širine jezgre (Scott vs. CV), curenje mase, mreža log π |
| `03_metropolis.ipynb` | ilustracija širine prijedloga, podešavanje σ₁/σ₂, burn-in, trace, ACF, ESS, R̂, usporedba s KDE-om i podacima, diskusija |
| `results/` | BAM-ovi, `reads_*.npz`, `target_*.npz`, sve slike (`*.png`) |

## Pokretanje (WSL Ubuntu)

Okruženje: `~/.venvs/bioinf2` (pysam, numpy, scipy, matplotlib, jupyterlab); minimap2 je u `/usr/local/bin`.

```bash
wsl -e bash -lc "cd /mnt/c/Users/filip/Documents/bioinf_2 && ~/.venvs/bioinf2/bin/jupyter lab"
```

Notebooke treba pokretati redom: 01, 02, 03. Notebook 01 preskače poravnanje ako BAM već postoji u `results/`.
Ukupno trajanje: ~30 s (01) + ~1 min (02) + ~1 min (03).

Napomena: `ecoli_PB.fastq` su PacBio **CLR** readovi (Q ≈ 10), ne HiFi, pa se koristi preset `map-pb`.
