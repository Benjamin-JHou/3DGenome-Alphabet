# AD-3DGenome-Alphabet

**Interpretable Deep Learning Identifies Candidate TAD Boundary Perturbations and Enhancer-Promoter Loop Variation at Alzheimer's Disease Risk Loci**

Companion code for the manuscript by Junyu Zhou, Hui Li, Yanmin Li, and Tongxiao Hu (*AI Chem.*, 2026).

This repository contains the full computational pipeline used to:

1. predict 3D-genome architecture (contact maps, TAD boundaries, chromatin loops) at 19 Alzheimer's disease (AD) GWAS risk loci using **AlphaGenome**;
2. benchmark the predictions against experimental **Hi-C** data from the 4D Nucleome consortium;
3. quantify allele-specific contact disruption for each lead GWAS variant;
4. integrate six orthogonal lines of evidence (Enformer sequence effects, AlphaFold structural impact, GENIE3 regulatory networks, g:Profiler enrichment, cell-type deconvolution, PubMed literature mining) into a composite **variant-prioritization** framework.

> ⚠️ **Scope note.** The variant-prioritization step evaluates **only the single lead GWAS variant per locus** and computes an approximate Bayes-factor-like scalar from the contact-map disruption score. It is **not** a statistical fine-mapping analysis: no GWAS association statistics, no LD matrix, and no 95% credible sets are used. See `scripts/run_fine_mapping.py` and the manuscript's *Limitations* section.

---

## Repository layout

```
AD-3DGenome-Alphabet/
├── README.md                  ← this file
├── LICENSE                    ← MIT
├── CITATION.cff               ← cite this work
├── requirements.txt           ← Python dependencies
├── .env.example               ← template for the AlphaGenome API key
├── .gitignore
└── scripts/
    ├── config.py              ← single source of truth: loci, cell types, params, paths
    ├── ad_3d_genome_analysis.py         ← end-to-end driver
    ├── check_cell_type_support.py       ← diagnostic: which cell types AlphaGenome supports
    ├── run_alphafold_analysis.py        ← AlphaFold3 missense structural impact (APOE/TREM2/PLCG2)
    ├── run_celltype_deconvolution.py    ← cell-type-specific disruption weighting
    ├── run_enformer_analysis.py         ← Enformer sequence-level variant-effect tracks
    ├── run_eqtl_integration.py          ← eQTL overlay
    ├── run_extended_analysis.py         ← extended 10-locus set
    ├── run_fine_mapping.py              ← variant-prioritization score (see scope note)
    ├── run_fine_mapping_viz.py          ← fine-mapping figures
    ├── run_grn_inference.py             ← GENIE3 gene-regulatory network
    ├── run_hic_validation.py            ← 4DN Hi-C download + benchmarking
    ├── run_literature_mining.py         ← PubMed evidence scoring
    ├── run_loop_analysis.py             ← chromatin loop detection
    ├── run_pathway_enrichment.py        ← g:Profiler GO/KEGG/Reactome enrichment
    ├── run_statistical_analysis.py      ← TAD/loop/disruption statistics
    ├── run_tad_analysis_fixed.py        ← insulation-score TAD boundary calling
    └── create_publication_figures.py    ← figure assembly
```

All paths are derived from `config.py` (relative to the repo root), so the code runs from any working directory.

---

## Requirements

- **Python ≥ 3.10** (developed on 3.13)
- **AlphaGenome API key** (Google). Request access at <https://alphagenome.deepmind.com>. The free tier is sufficient for the 19 loci analyzed here.
- ~3 GB free disk for the GRCh38 reference FASTA (Enformer only).
- Internet access for AlphaGenome, CADD, 4D Nucleome, and PubMed/Entrez.

### Install

```bash
git clone https://github.com/Benjamin-JHou/3DGenome-Alphabet.git
cd AD-3DGenome-Alphabet
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure the API key

```bash
cp .env.example .env
# edit .env and replace your_api_key_here with your AlphaGenome API key
```

`config.py` reads `ALPHAGENOME_API_KEY` from `.env` (via `python-dotenv`) or from the environment. Scripts that need the API will print a warning and exit if the key is missing.

---

## Reproducing the analysis

All stochastic steps use a **fixed random seed of 42** (`numpy` and GENIE3 `seed=42`), so results are bit-reproducible given the same AlphaGenome API responses (which are deterministic server-side).

### Recommended run order

The pipeline has data dependencies. Run in this order:

```bash
# 1. Core 3D-genome predictions + variant effects (needs AlphaGenome API)
python scripts/ad_3d_genome_analysis.py

# 2. Variant-prioritization score (produces fine_mapping_results.csv,
#    which is an INPUT to several downstream scripts)
python scripts/run_fine_mapping.py

# 3. Orthogonal evidence layers
python scripts/run_enformer_analysis.py        # needs GRCh38 FASTA (see below)
python scripts/run_alphafold_analysis.py
python scripts/run_hic_validation.py           # downloads 4DN .mcool files
python scripts/run_grn_inference.py
python scripts/run_pathway_enrichment.py
python scripts/run_literature_mining.py        # needs network + Entrez email
python scripts/run_celltype_deconvolution.py
python scripts/run_eqtl_integration.py

# 4. Statistics + figures
python scripts/run_statistical_analysis.py
python scripts/run_extended_analysis.py
python scripts/create_publication_figures.py
python scripts/run_fine_mapping_viz.py
```

### Reference genome for Enformer

Enformer requires a local GRCh38 FASTA. Install it once with `genomepy`:

```bash
pip install genomepy
genomepy install hg38 GRCh38 --label primary
# config.py expects: data/GRCh38_primary.fa  (symlink or copy the genomepy file there)
```

If the FASTA is absent, `run_enformer_analysis.py` will print instructions and exit rather than silently producing placeholder output.

### Hi-C benchmarking data

`run_hic_validation.py` fetches `.mcool` files on demand from the 4D Nucleome Data Portal. The seven datasets used are listed in `config.py` and in manuscript **Supplementary Table S6**:

| Cell line | 4DN accession |
|---|---|
| H1-hESC (primary) | `4DNFI9GMP2J8` |
| H1-hESC rep2 / rep3 | `4DNFI6HDY7WZ`, `4DNFI82R42AD` |
| HCT116 | `4DNFIFLDVASC` |
| HFFc6 | `4DNFI9FVHJZQ` |
| IMR-90 | `4DNFIJTOIGOI` |
| GM12878 | `4DNFIXP4QG5B` |

URL pattern: `https://data.4dnucleome.org/files-processed/<ID>@mcool`. If a download fails (network, auth, quota), the script falls back to a clearly-labeled internal-consistency check and writes `<gene>_HiC_internal_consistency.png` instead of the experimental comparison.

---

## Key parameters (reproducibility)

All parameters live in `scripts/config.py`. The most important:

| Parameter | Value | Config key |
|---|---|---|
| Input window per locus | 1,048,576 bp (±500 kb) | `SEQUENCE_LENGTH_1MB` |
| Contact-map resolution | 2,048 bp | `CONTACT_MAP_RESOLUTION_BP` |
| Primary prediction cell type | H1-hESC (`EFO:0002791`) | `DEFAULT_CONTACT_MAP_CELL` |
| TAD insulation window | 5 bins (~10 kb) | `TAD_INSULATION_WINDOW` |
| TAD min inter-peak separation | 10 bins (~20 kb) | `TAD_MIN_DISTANCE_BINS` |
| TAD prominence threshold | 0.01 | `TAD_MIN_PROMINENCE` |
| Loop call threshold | 95th-pct observed-vs-expected | `run_loop_analysis.py` |
| Composite score weights | 0.4 Enformer + 0.3 contact + 0.3 CADD | `run_enformer_analysis.py` |
| GENIE3 trees | 100 | `run_grn_inference.py` |
| Random seed | **42** | all stochastic scripts |

A full parameter table, including exact code locations, is in manuscript **Supplementary Table S7**.

---

## Output

Each script writes results to a project-relative output directory (`figures/`, `fine_mapping/`, `tad_boundaries/`, `111HiC_validation/`, `statistical_results/`, etc., all derived in `config.py`). These are git-ignored; re-running the pipeline regenerates them.

The headline output is `fine_mapping/fine_mapping_results.csv` — 19 rows, one per lead variant, with disruption scores, the approximate Bayes-factor-like scalar, and CADD Phred scores. This corresponds to manuscript **Table 1**.

---

## Data sources & software versions

Full identifiers (4DN accessions, GEO IDs, software versions) are in manuscript **Supplementary Table S6**. Summary:

- **AlphaGenome** — <https://alphagenome.deepmind.com>, Python package `alphagenome >= 0.2.0`
- **GWAS summary statistics** — Bellenguez et al., *Nat Genet* 54:412–436 (2022); replication: Wightman et al. 2021
- **Hi-C** — 4D Nucleome Data Portal (accessions above)
- **CADD** — v1.6, GRCh38
- **Reference genome** — GRCh38 primary assembly

---

## Limitations & honest disclosures

We want users of this code to interpret outputs correctly:

1. **Not fine-mapping.** The variant-prioritization score in `run_fine_mapping.py` is a deterministic transform of the contact-map disruption score. It does **not** use GWAS association statistics or LD, and does not produce credible sets.
2. **Cell line.** All AlphaGenome predictions and Hi-C benchmarking use **H1-hESC**, not neurons or microglia. Predicted disruptions are testable hypotheses for AD-relevant cell types, not validated findings.
3. **Resolution floor.** AlphaGenome contact maps are at 2,048 bp; 16 of 19 variants share an identical ΔContact value (0.015625 = 2/128) because of this quantization.
4. **API dependency.** Scripts that call AlphaGenome require a valid API key. Without one they exit cleanly rather than fabricating data.

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite both the manuscript and this repository:

```bibtex
@article{Zhou2026AD3D,
  title   = {Interpretable Deep Learning Identifies Candidate TAD Boundary
             Perturbations and Enhancer-Promoter Loop Variation at
             Alzheimer's Disease Risk Loci},
  author  = {Zhou, Junyu and Li, Hui and Li, Yanmin and Hu, Tongxiao},
  journal = {AI Chem.},
  year    = {2026},
  note    = {Code: https://github.com/Benjamin-JHou/3DGenome-Alphabet, v1.0}
}
```

## Contact

Junyu Zhou — see manuscript correspondence. For code issues, please open a GitHub Issue.
