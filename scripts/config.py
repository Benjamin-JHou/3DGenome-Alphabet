"""
AD_3D_Genome - Shared Configuration Module

This module is the single source of truth for all configuration
parameters across the AD_3D_Genome analysis pipeline.

Usage:
    from config import AD_SNPS, PRIMARY_AD_SNPS, EXTENDED_AD_SNPS, CELL_TYPES, ...

Environment Variables:
    ALPHAGENOME_API_KEY: Your AlphaGenome API key (required)
"""

import os

# ============================================================
# API Configuration
# ============================================================

API_KEY = os.environ.get("ALPHAGENOME_API_KEY", "")
if not API_KEY:
    # Try loading from .env file
    _dotenv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(_dotenv):
        for _line in open(_dotenv):
            _line = _line.strip()
            if _line.startswith("ALPHAGENOME_API_KEY="):
                API_KEY = _line.split("=", 1)[1].strip()
                break
    if not API_KEY:
        import warnings
        warnings.warn(
            "ALPHAGENOME_API_KEY not set. Scripts requiring API access will fail. "
            "Set it via: export ALPHAGENOME_API_KEY=your_key_here"
        )

# ============================================================
# Project Paths (relative to this file)
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = PROJECT_ROOT
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

# Analysis subdirectories
TAD_DIR = os.path.join(PROJECT_ROOT, "TAD_analysis")
LOOP_DIR = os.path.join(PROJECT_ROOT, "Loop_analysis")
FINE_MAPPING_DIR = os.path.join(PROJECT_ROOT, "fine_mapping")
HIC_VALIDATION_DIR = os.path.join(PROJECT_ROOT, "HiC_validation")
EQTL_DIR = os.path.join(PROJECT_ROOT, "eQTL_integration")
EXTENDED_DIR = os.path.join(PROJECT_ROOT, "extended_analysis")
MULTI_DIR = os.path.join(PROJECT_ROOT, "multi_omics_analysis")

# Phase 2 AI analysis subdirectories
ENFORMER_DIR = os.path.join(PROJECT_ROOT, "enformer_analysis")
ALPHAFOLD_DIR = os.path.join(PROJECT_ROOT, "alphafold_analysis")
PATHWAY_DIR = os.path.join(PROJECT_ROOT, "pathway_enrichment")
LITERATURE_DIR = os.path.join(PROJECT_ROOT, "literature_mining")
GRN_DIR = os.path.join(PROJECT_ROOT, "grn_inference")
CELLTYPE_DIR = os.path.join(PROJECT_ROOT, "celltype_deconvolution")

# Create directories if they don't exist
for _dir in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, TAD_DIR, LOOP_DIR,
            FINE_MAPPING_DIR, HIC_VALIDATION_DIR, EQTL_DIR, EXTENDED_DIR, MULTI_DIR,
            ENFORMER_DIR, ALPHAFOLD_DIR, PATHWAY_DIR, LITERATURE_DIR, GRN_DIR, CELLTYPE_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ============================================================
# AlphaGenome Cell Type Definitions
# ============================================================

# IMPORTANT: AlphaGenome Contact Maps only support 12 specific cell line ontology terms.
# NO brain/neuron terms are available for Contact Maps.
# RNA-seq, ATAC, CAGE, ChIP-Histone, Splice Junctions support many brain-related terms.

# Contact Maps: Use H1-hESC as best available proxy for neural lineage
# H1-hESC is a pluripotent stem cell that can differentiate into neural lineages
CONTACT_MAP_CELL_TYPES = [
    {"name": "H1-hESC", "term": "EFO:0002791", "description": "H1 human embryonic stem cell - pluripotent, neural lineage proxy"},
    {"name": "GM12878", "term": "EFO:0002784", "description": "GM12878 B-lymphoblastoid - extensive ENCODE epigenomics"},
    {"name": "HCT116", "term": "EFO:0002824", "description": "HCT116 colorectal carcinoma - used in initial analysis"},
]

# Default cell type for Contact Maps
DEFAULT_CONTACT_MAP_CELL = "EFO:0002791"  # H1-hESC

# Multi-omics: Use real brain/neuron ontology terms where supported
# These are supported for RNA-seq, ATAC, CAGE, ChIP-Histone, Splice Junctions
MULTI_OMICS_CELL_TYPES = [
    {"name": "Brain", "term": "UBERON:0000955", "description": "Brain tissue - frontal cortex, cerebellum etc."},
    {"name": "Frontal Cortex", "term": "UBERON:0001870", "description": "Frontal cortex - directly relevant to AD"},
    {"name": "Neuronal Stem Cell", "term": "CL:0000047", "description": "Neuronal stem cell"},
    {"name": "Motor Neuron", "term": "CL:0000100", "description": "Motor neuron"},
    {"name": "Purkinje Cell", "term": "CL:0000121", "description": "Purkinje cell (cerebellar neuron)"},
    {"name": "Astrocyte", "term": "CL:0000127", "description": "Astrocyte - glial cell, AD-relevant"},
    {"name": "H1-hESC", "term": "EFO:0002791", "description": "H1 embryonic stem cell - for cross-tissue comparison"},
]

# Default cell type for multi-omics outputs
DEFAULT_MULTI_OMICS_CELL = "UBERON:0000955"  # Brain

# ============================================================
# AD GWAS Risk Variants - PRIMARY SET (9 genes)
# ============================================================
# Source: Bellenguez et al., Nature Genetics 2022, Lancet Neurology 2022
# Selected based on genome-wide significance (p < 5e-8), replication,
# and relevance to AD pathways (Aβ, tau, neuroinflammation, lysosome)

PRIMARY_AD_SNPS = [
    {
        "gene": "APOE",
        "rsid": "rs429358",
        "chrom": "chr19",
        "pos": 44908684,
        "ref": "T",
        "alt": "C",
        "interval_center": 44900000,
        "gene_start": 44905400,
        "gene_end": 44909318,
        "function": "Missense (Cys130Arg, ε4 allele) - strongest AD risk factor",
        "pathway": "Aβ metabolism, lipid transport",
        "mechanism": "Increased Aβ aggregation, reduced clearance",
    },
    {
        "gene": "BIN1",
        "rsid": "rs6733839",
        "chrom": "chr2",
        "pos": 127135234,
        "ref": "C",
        "alt": "T",
        "interval_center": 127100000,
        "gene_start": 127132000,
        "gene_end": 127235000,
        "function": "Intron - Tau pathology, microglia",
        "pathway": "Tau pathophysiology",
        "mechanism": "Impaired Tau clearance, altered neuronal activity",
    },
    {
        "gene": "TREM2",
        "rsid": "rs75932628",
        "chrom": "chr6",
        "pos": 41161514,
        "ref": "C",
        "alt": "T",
        "interval_center": 41160000,
        "gene_start": 41159500,
        "gene_end": 41171000,
        "function": "Missense (Arg47His) - microglia function",
        "pathway": "Neuroinflammation, microglia",
        "mechanism": "Impaired microglial phagocytosis, Aβ clearance",
    },
    {
        "gene": "CLU",
        "rsid": "rs11136000",
        "chrom": "chr8",
        "pos": 27607002,
        "ref": "T",
        "alt": "C",
        "interval_center": 27600000,
        "gene_start": 27546000,
        "gene_end": 27664000,
        "function": "Intron - Aβ clearance",
        "pathway": "Aβ metabolism",
        "mechanism": "Reduced clusterin-mediated Aβ clearance",
    },
    {
        "gene": "SORL1",
        "rsid": "rs11218343",
        "chrom": "chr11",
        "pos": 121564878,
        "ref": "T",
        "alt": "C",
        "interval_center": 121550000,
        "gene_start": 121450000,
        "gene_end": 121640000,
        "function": "Intron - APP processing",
        "pathway": "APP processing",
        "mechanism": "Altered APP trafficking, increased Aβ production",
    },
    {
        "gene": "MEF2C",
        "rsid": "rs190982",
        "chrom": "chr5",
        "pos": 88927603,
        "ref": "G",
        "alt": "A",
        "interval_center": 88920000,
        "gene_start": 88720000,
        "gene_end": 88940000,
        "function": "Intron - transcription factor",
        "pathway": "Synaptic function, neurodevelopment",
        "mechanism": "Altered neuronal gene regulation",
    },
    {
        "gene": "PICALM",
        "rsid": "rs3851179",
        "chrom": "chr11",
        "pos": 86157598,
        "ref": "T",
        "alt": "C",
        "interval_center": 86150000,
        "gene_start": 85800000,
        "gene_end": 86400000,
        "function": "Intron - endocytosis",
        "pathway": "Endocytosis, synaptic vesicle trafficking",
        "mechanism": "Altered clathrin-mediated endocytosis, Aβ production",
    },
    {
        "gene": "GRN",
        "rsid": "rs5848",
        "chrom": "chr17",
        "pos": 44352876,
        "ref": "C",
        "alt": "T",
        "interval_center": 44350000,
        "gene_start": 44320000,
        "gene_end": 44377000,
        "function": "3'UTR - lysosomal function",
        "pathway": "Lysosomal function, inflammation",
        "mechanism": "Increased progranulin secretion, altered lysosomal function",
    },
    {
        "gene": "TMEM106B",
        "rsid": "rs1990621",
        "chrom": "chr7",
        "pos": 12244247,
        "ref": "C",
        "alt": "G",
        "interval_center": 12240000,
        "gene_start": 12170000,
        "gene_end": 12280000,
        "function": "Intergenic - lysosome, FTD/AD",
        "pathway": "Lysosomal function",
        "mechanism": "Altered lysosomal function, risk for FTD and AD",
    },
]

# ============================================================
# AD GWAS Risk Variants - EXTENDED SET (10 genes)
# ============================================================

EXTENDED_AD_SNPS = [
    {
        "gene": "LRP1",
        "rsid": "rs11172113",
        "chrom": "chr12",
        "pos": 57294337,
        "ref": "C",
        "alt": "T",
        "interval_center": 57290000,
        "gene_start": 57220000,
        "gene_end": 57500000,
        "function": "Aβ clearance, lipid metabolism",
        "pathway": "Aβ clearance",
        "mechanism": "Altered LRP1-mediated Aβ clearance",
    },
    {
        "gene": "ABCA7",
        "rsid": "rs3756176",
        "chrom": "chr19",
        "pos": 1040307,
        "ref": "T",
        "alt": "C",
        "interval_center": 1040000,
        "gene_start": 990000,
        "gene_end": 1100000,
        "function": "Lipid transport, phagocytosis",
        "pathway": "Lipid metabolism",
        "mechanism": "Loss of ABCA7 function enhances Aβ accumulation",
    },
    {
        "gene": "PLCG2",
        "rsid": "rs72896395",
        "chrom": "chr16",
        "pos": 81791303,
        "ref": "G",
        "alt": "A",
        "interval_center": 81790000,
        "gene_start": 81700000,
        "gene_end": 81900000,
        "function": "Microglial signaling, lipid metabolism",
        "pathway": "Immune response",
        "mechanism": "Gain-of-function in microglial signaling",
    },
    {
        "gene": "INPP5D",
        "rsid": "rs35349669",
        "chrom": "chr2",
        "pos": 233284837,
        "ref": "C",
        "alt": "T",
        "interval_center": 233280000,
        "gene_start": 233100000,
        "gene_end": 233350000,
        "function": "Microglial signaling, SHIP1 phosphatase",
        "pathway": "Immune response",
        "mechanism": "Altered microglial PI3K signaling",
    },
    {
        "gene": "ADAM10",
        "rsid": "rs514182",
        "chrom": "chr15",
        "pos": 58891855,
        "ref": "T",
        "alt": "C",
        "interval_center": 58890000,
        "gene_start": 58600000,
        "gene_end": 59200000,
        "function": "Alpha-secretase, APP processing",
        "pathway": "APP processing",
        "mechanism": "Altered alpha-secretase activity, APP shedding",
    },
    {
        "gene": "SIGLEC3",
        "rsid": "rs3865444",
        "chrom": "chr19",
        "pos": 51283569,
        "ref": "C",
        "alt": "A",
        "interval_center": 51280000,
        "gene_start": 51250000,
        "gene_end": 51320000,
        "function": "Microglial inhibition receptor",
        "pathway": "Immune response",
        "mechanism": "Altered microglial inhibition, enhanced inflammation",
    },
    {
        "gene": "ABI3",
        "rsid": "rs61614717",
        "chrom": "chr17",
        "pos": 42818585,
        "ref": "G",
        "alt": "A",
        "interval_center": 42815000,
        "gene_start": 42750000,
        "gene_end": 42900000,
        "function": "Microglia function, TREM2 signaling",
        "pathway": "Microglia",
        "mechanism": "Impaired microglial function, phagocytosis",
    },
    {
        "gene": "C4A",
        "rsid": "rs10948379",
        "chrom": "chr6",
        "pos": 31982842,
        "ref": "G",
        "alt": "A",
        "interval_center": 31980000,
        "gene_start": 31900000,
        "gene_end": 32060000,
        "function": "Complement system, synaptic pruning",
        "pathway": "Complement",
        "mechanism": "Enhanced complement activation, synaptic loss",
    },
    {
        "gene": "LAMB1",
        "rsid": "rs12709456",
        "chrom": "chr7",
        "pos": 107576523,
        "ref": "C",
        "alt": "G",
        "interval_center": 107570000,
        "gene_start": 107400000,
        "gene_end": 107700000,
        "function": "Extracellular matrix, cell adhesion",
        "pathway": "ECM",
        "mechanism": "Altered brain ECM, BBB integrity",
    },
    {
        "gene": "USP6NL",
        "rsid": "rs1237999",
        "chrom": "chr10",
        "pos": 11535958,
        "ref": "T",
        "alt": "C",
        "interval_center": 11530000,
        "gene_start": 11400000,
        "gene_end": 11700000,
        "function": "Endocytosis, protein trafficking",
        "pathway": "Endocytosis",
        "mechanism": "Altered endosomal trafficking, protein degradation",
    },
]

# All AD SNPs (primary + extended)
ALL_AD_SNPS = PRIMARY_AD_SNPS + EXTENDED_AD_SNPS

# ============================================================
# Analysis Parameters
# ============================================================

# Interval size for contact map predictions (1 Mb centered on gene)
INTERVAL_SIZE_BP = 1_000_000  # 1 Mb

# Contact map resolution (AlphaGenome native)
CONTACT_MAP_RESOLUTION_BP = 2048  # ~2 kb bins

# TAD analysis parameters
TAD_INSULATION_WINDOW = 5  # bins for insulation score calculation
TAD_MIN_DISTANCE_BINS = 10  # minimum distance for peak finding
TAD_MIN_PROMINENCE = 0.01  # minimum prominence for TAD boundary detection

# Loop detection parameters
LOOP_SCORE_THRESHOLD_PERCENTILE = 95  # percentile for loop detection threshold

# Statistical parameters
RANDOM_SNP_BACKGROUND_N = 1000  # number of random SNPs for enrichment testing
PERMUTATION_N = 1000  # number of permutations for empirical p-values

# Reference genome
REFERENCE_GENOME = "GRCh38"

# ============================================================
# External Data Sources
# ============================================================

CADD_API_URL = "https://cadd.gs.washington.edu/api/v1.6/score"
CADD_GENOME = "GRCh38"

# 4DN Brain Hi-C datasets for validation (to be downloaded)
# These will be used for real Hi-C validation in Phase 3b
BRAIN_HIC_DATASETS = [
    # PsychENCODE neuronal differentiation Hi-C
    {"name": "PsychENCODE_fetal_brain", "geo": "GSE87112", "description": "Fetal brain Hi-C"},
    # Additional brain Hi-C to be identified
]

# ============================================================
# UniProt IDs for all 19 AD genes
# ============================================================

UNIPROT_IDS = {
    "APOE": "P02649",
    "BIN1": "O00499",
    "TREM2": "Q9NZC2",
    "CLU": "P10909",
    "SORL1": "Q92673",
    "MEF2C": "Q06413",
    "PICALM": "Q13404",
    "GRN": "P28799",
    "TMEM106B": "Q9NUM4",
    "LRP1": "Q07954",
    "ABCA7": "Q8IY47",
    "PLCG2": "P16885",
    "INPP5D": "Q15758",
    "ADAM10": "O14672",
    "SIGLEC3": "O43914",
    "ABI3": "Q9P2A4",
    "C4A": "P0C0L4",
    "LAMB1": "P07942",
    "USP6NL": "Q92738",
}

# ============================================================
# Missense Variants (for AlphaFold structural analysis)
# ============================================================

MISSENSE_VARIANTS = [
    {
        "gene": "APOE",
        "rsid": "rs429358",
        "uniprot": "P02649",
        "ref_aa": "C",
        "alt_aa": "R",
        "protein_position": 130,
        "description": "Cys130Arg (epsilon4-defining change)",
    },
    {
        "gene": "TREM2",
        "rsid": "rs75932628",
        "uniprot": "Q9NZC2",
        "ref_aa": "R",
        "alt_aa": "H",
        "protein_position": 47,
        "description": "Arg47His (R47H, loss-of-function)",
    },
    {
        "gene": "PLCG2",
        "rsid": "rs72896395",
        "uniprot": "P16885",
        "ref_aa": "P",
        "alt_aa": "R",
        "protein_position": 522,
        "description": "Pro522Arg (P522R, gain-of-function, protective)",
    },
]

# ============================================================
# Enformer Parameters
# ============================================================

ENFORMER_SEQUENCE_LENGTH = 393216  # 393,216 bp input (Enformer default)
ENFORMER_BIN_SIZE = 128  # 128 bp output resolution
ENFORMER_NUM_TRACKS = 5313  # number of genomic tracks predicted

# Reference genome FASTA path (download GRCh38 via genomepy or Ensembl)
REFERENCE_FASTA = os.path.join(DATA_DIR, "GRCh38_primary.fa")

# ============================================================
# Literature Mining Parameters
# ============================================================

PUBMED_EMAIL = os.environ.get("PUBMED_EMAIL", "")
PUBMED_MAX_RESULTS_PER_VARIANT = 50

# Evidence type weights for literature scoring
EVIDENCE_WEIGHTS = {
    "functional": 3.0,
    "expression": 2.0,
    "association": 1.0,
    "review": 0.5,
}

# ============================================================
# GRN Inference Parameters
# ============================================================

GRN_NUM_NEIGHBORS = 50  # genes to expand per locus
GRN_TREE_COUNT = 100  # GENIE3 regression trees
GRN_HUB_TOP_K = 10  # top hub regulators to report

# ============================================================
# Cell-Type Deconvolution Parameters
# ============================================================

BRAIN_CELL_TYPES = ["neuron", "microglia", "astrocyte", "oligodendrocyte", "endothelial"]
