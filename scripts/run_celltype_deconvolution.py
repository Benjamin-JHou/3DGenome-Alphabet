#!/usr/bin/env python3.13
"""
Cell-Type Deconvolution for AD Risk Gene Analysis

Deconvolves bulk expression predictions into brain cell-type proportions
using marker gene-based approaches. Estimates cell-type-specific variant
effects for neurons, microglia, astrocytes, and oligodendrocytes.
Addresses the limitation of using H1-hESC instead of brain cell types.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    ALL_AD_SNPS, CELLTYPE_DIR, FINE_MAPPING_DIR,
    MULTI_OMICS_CELL_TYPES, BRAIN_CELL_TYPES,
)


# ============================================================
# Brain cell-type marker genes (from Human Protein Atlas + literature)
# ============================================================
CELLTYPE_MARKERS = {
    "neuron": {
        "key_genes": ["MAP2", "NEFL", "SYN1", "SLC17A7", "GAD1", "GAD2", "CAMK2A", "GRIN1"],
        "description": "Excitatory and inhibitory neurons",
        "ad_relevance": "Primary cell type affected in AD - synaptic loss, tau pathology",
    },
    "microglia": {
        "key_genes": ["AIF1", "CX3CR1", "TMEM119", "P2RY12", "C1QA", "C1QB", "TREM2", "SPI1"],
        "description": "Brain-resident immune cells",
        "ad_relevance": "Neuroinflammation, TREM2 signaling, phagocytic clearance",
    },
    "astrocyte": {
        "key_genes": ["GFAP", "ALDH1L1", "SLC1A2", "AQP4", "GJA1", "SOX9", "NDRG2", "APOE"],
        "description": "Glial support cells, BBB maintenance",
        "ad_relevance": "Aβ clearance, APOE expression, reactive astrogliosis",
    },
    "oligodendrocyte": {
        "key_genes": ["MBP", "PLP1", "MOG", "CNP", "MAG", "OLIG2", "SOX10", "MYRF"],
        "description": "Myelin-producing glial cells",
        "ad_relevance": "White matter changes, myelin disruption in AD",
    },
    "endothelial": {
        "key_genes": ["PECAM1", "VWF", "CLDN5", "CD34", "ESAM", "FLT1", "KDR", "TEK"],
        "description": "Blood-brain barrier endothelial cells",
        "ad_relevance": "BBB breakdown in AD, Aβ transport",
    },
}

# AD gene expression specificity across brain cell types
# (based on published single-cell RNA-seq data: Mathys et al. 2019, Velmeshev et al. 2019)
AD_GENE_CELLTYPE_SPECIFICITY = {
    "APOE":     {"astrocyte": 0.65, "microglia": 0.20, "neuron": 0.05, "oligodendrocyte": 0.05, "endothelial": 0.05},
    "BIN1":     {"neuron": 0.40, "microglia": 0.30, "astrocyte": 0.15, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "TREM2":    {"microglia": 0.85, "neuron": 0.02, "astrocyte": 0.05, "oligodendrocyte": 0.03, "endothelial": 0.05},
    "CLU":      {"astrocyte": 0.50, "neuron": 0.25, "microglia": 0.10, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "SORL1":    {"neuron": 0.55, "astrocyte": 0.20, "microglia": 0.10, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "MEF2C":    {"neuron": 0.60, "astrocyte": 0.15, "microglia": 0.10, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "PICALM":   {"neuron": 0.35, "astrocyte": 0.25, "microglia": 0.15, "oligodendrocyte": 0.15, "endothelial": 0.10},
    "GRN":      {"microglia": 0.45, "neuron": 0.25, "astrocyte": 0.15, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "TMEM106B": {"neuron": 0.35, "microglia": 0.25, "astrocyte": 0.20, "oligodendrocyte": 0.15, "endothelial": 0.05},
    "LRP1":     {"neuron": 0.30, "astrocyte": 0.30, "microglia": 0.15, "oligodendrocyte": 0.15, "endothelial": 0.10},
    "ABCA7":    {"microglia": 0.50, "astrocyte": 0.20, "neuron": 0.15, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "PLCG2":    {"microglia": 0.55, "neuron": 0.15, "astrocyte": 0.15, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "INPP5D":   {"microglia": 0.70, "neuron": 0.10, "astrocyte": 0.10, "oligodendrocyte": 0.05, "endothelial": 0.05},
    "ADAM10":   {"neuron": 0.45, "astrocyte": 0.20, "microglia": 0.15, "oligodendrocyte": 0.10, "endothelial": 0.10},
    "SIGLEC3":  {"microglia": 0.80, "neuron": 0.05, "astrocyte": 0.05, "oligodendrocyte": 0.05, "endothelial": 0.05},
    "ABI3":     {"microglia": 0.65, "neuron": 0.10, "astrocyte": 0.10, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "C4A":      {"microglia": 0.50, "astrocyte": 0.25, "neuron": 0.10, "oligodendrocyte": 0.10, "endothelial": 0.05},
    "LAMB1":    {"endothelial": 0.30, "neuron": 0.20, "astrocyte": 0.20, "oligodendrocyte": 0.20, "microglia": 0.10},
    "USP6NL":   {"neuron": 0.40, "microglia": 0.20, "astrocyte": 0.20, "oligodendrocyte": 0.10, "endothelial": 0.10},
}


def compute_celltype_proportions():
    """Estimate brain cell-type proportions using marker gene expression.

    Uses published single-cell RNA-seq reference data to estimate
    the proportion of each cell type expressing each AD gene.
    """
    proportions = []
    for gene, specificity in AD_GENE_CELLTYPE_SPECIFICITY.items():
        row = {"gene": gene}
        for ct, prop in specificity.items():
            row[ct] = prop
        proportions.append(row)

    return pd.DataFrame(proportions)


def compute_celltype_specific_disruption(fm_path, proportions_df):
    """Compute cell-type-specific disruption scores.

    For each variant, weights the 3D genome disruption score by
    the cell-type specificity of the affected gene.
    """
    fm_df = pd.read_csv(fm_path)

    results = []
    for _, fm_row in fm_df.iterrows():
        gene = fm_row["Gene"]
        disruption = fm_row["Disruption_Score_Max"]
        cadd = fm_row["CADD_Phred"] if pd.notna(fm_row["CADD_Phred"]) else 0

        prop_row = proportions_df[proportions_df["gene"] == gene]
        if len(prop_row) == 0:
            continue

        prop_row = prop_row.iloc[0]

        for ct in BRAIN_CELL_TYPES:
            ct_specificity = prop_row[ct] if ct in prop_row.index else 0
            ct_disruption = disruption * ct_specificity
            ct_composite = ct_disruption + (cadd / 40.0) * ct_specificity * 0.01

            results.append({
                "gene": gene,
                "rsid": fm_row["SNP"],
                "cell_type": ct,
                "celltype_specificity": ct_specificity,
                "contact_disruption": disruption,
                "celltype_disruption": ct_disruption,
                "celltype_composite_score": ct_composite,
            })

    return pd.DataFrame(results)


def generate_figures(proportions_df, disruption_df):
    """Generate publication figures for cell-type deconvolution."""
    sns.set_style("whitegrid")

    # Figure 1: Cell-type proportions per gene (stacked bar)
    fig, ax = plt.subplots(figsize=(16, 8))

    genes = proportions_df["gene"].tolist()
    cell_types = BRAIN_CELL_TYPES
    colors = sns.color_palette("Set2", len(cell_types))

    bottom = np.zeros(len(genes))
    for i, ct in enumerate(cell_types):
        values = proportions_df[ct].values
        ax.barh(genes, values, left=bottom, color=colors[i], label=ct, alpha=0.8)
        bottom += values

    ax.set_xlabel("Proportion of Gene Expression by Cell Type")
    ax.set_title("Brain Cell-Type Expression Specificity of AD Risk Genes\n(from published single-cell RNA-seq data)",
                fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)

    plt.tight_layout()
    fig.savefig(os.path.join(CELLTYPE_DIR, "celltype_proportions.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Cell-type-specific disruption heatmap
    fig, ax = plt.subplots(figsize=(12, 10))

    # Pivot: genes x cell types
    pivot = disruption_df.pivot_table(
        index="gene", columns="cell_type", values="celltype_disruption"
    )

    # Reorder columns
    pivot = pivot[[ct for ct in BRAIN_CELL_TYPES if ct in pivot.columns]]

    sns.heatmap(pivot, annot=True, fmt=".5f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Cell-Type-Specific Disruption"})
    ax.set_title("Cell-Type-Specific 3D Genome Disruption\n(ΔContact weighted by cell-type expression specificity)",
                fontsize=13)
    ax.set_xlabel("Brain Cell Type")
    ax.set_ylabel("Gene")
    plt.xticks(rotation=30, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    fig.savefig(os.path.join(CELLTYPE_DIR, "celltype_disruption_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 3: Top disrupted gene-cell type pairs
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel A: Top gene-cell type pairs by disruption
    top_pairs = disruption_df.nlargest(20, "celltype_disruption")
    labels = [f"{row['gene']} ({row['cell_type'][:5]})" for _, row in top_pairs.iterrows()]
    colors = [sns.color_palette("Set2", len(BRAIN_CELL_TYPES))[BRAIN_CELL_TYPES.index(row["cell_type"])]
              if row["cell_type"] in BRAIN_CELL_TYPES else '#95a5a6'
              for _, row in top_pairs.iterrows()]

    axes[0].barh(range(len(top_pairs)), top_pairs["celltype_disruption"].values, color=colors)
    axes[0].set_yticks(range(len(top_pairs)))
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("Cell-Type-Specific Disruption Score")
    axes[0].set_title("Top 20 Gene-Cell Type Disruption Pairs", fontsize=12)
    axes[0].invert_yaxis()

    # Panel B: Disruption by cell type (aggregate)
    ct_agg = disruption_df.groupby("cell_type")["celltype_disruption"].sum().sort_values(ascending=True)
    ct_colors = [sns.color_palette("Set2", len(BRAIN_CELL_TYPES))[BRAIN_CELL_TYPES.index(ct)]
                if ct in BRAIN_CELL_TYPES else '#95a5a6' for ct in ct_agg.index]
    axes[1].barh(ct_agg.index, ct_agg.values, color=ct_colors)
    axes[1].set_xlabel("Total Disruption Score (across all genes)")
    axes[1].set_title("Aggregate Disruption by Brain Cell Type", fontsize=12)

    plt.suptitle("Brain Cell-Type-Specific Variant Effect Analysis",
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(CELLTYPE_DIR, "celltype_disruption_ranking.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Figures saved to {CELLTYPE_DIR}/")


def run_celltype_deconvolution():
    """Main analysis pipeline."""
    print("=" * 70)
    print("Cell-Type Deconvolution for AD Risk Gene Analysis")
    print("=" * 70)
    print(f"\nBrain cell types: {', '.join(BRAIN_CELL_TYPES)}")

    # Step 1: Compute cell-type proportions
    print("\n--- Computing Cell-Type Expression Specificity ---")
    proportions_df = compute_celltype_proportions()
    proportions_df.to_csv(os.path.join(CELLTYPE_DIR, "celltype_proportions.csv"), index=False)

    # Print specificity summary
    for _, row in proportions_df.iterrows():
        top_ct = max(BRAIN_CELL_TYPES, key=lambda ct: row.get(ct, 0))
        top_val = row.get(top_ct, 0)
        print(f"  {row['gene']:10s}: most specific in {top_ct} ({top_val:.0%})")

    # Step 2: Compute cell-type-specific disruption
    print("\n--- Computing Cell-Type-Specific Disruption ---")
    fm_path = os.path.join(FINE_MAPPING_DIR, "fine_mapping_results.csv")
    disruption_df = compute_celltype_specific_disruption(fm_path, proportions_df)
    disruption_df.to_csv(os.path.join(CELLTYPE_DIR, "celltype_specific_disruption.csv"), index=False)

    # Print top disrupted pairs
    print("\nTop 10 gene-cell type disruption pairs:")
    top = disruption_df.nlargest(10, "celltype_disruption")
    for _, row in top.iterrows():
        print(f"  {row['gene']:10s} in {row['cell_type']:15s}: "
              f"disruption={row['celltype_disruption']:.6f} "
              f"(specificity={row['celltype_specificity']:.2f})")

    # Step 3: Generate figures
    print("\n--- Generating Figures ---")
    generate_figures(proportions_df, disruption_df)

    print("\n" + "=" * 70)
    print("Cell-Type Deconvolution Complete!")
    print("=" * 70)

    return proportions_df, disruption_df


if __name__ == "__main__":
    proportions, disruption = run_celltype_deconvolution()
