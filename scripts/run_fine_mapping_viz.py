#!/usr/bin/env python3.13
"""
Publication-Quality Fine-Mapping Visualization

Creates publication-quality figures from fine-mapping results (run run_fine_mapping.py first).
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
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import FINE_MAPPING_DIR


def load_data():
    """Load fine-mapping results CSV."""
    csv_path = os.path.join(FINE_MAPPING_DIR, "fine_mapping_results.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Fine-mapping results not found: {csv_path}\n"
            "Run run_fine_mapping.py first to generate results."
        )
    df = pd.read_csv(csv_path)
    return df


def create_manuscript_figure(df):
    """Create publication-quality fine-mapping figure."""
    plt.style.use('seaborn-v0_8-whitegrid')

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1])

    # Panel A: Disruption score bar plot
    ax1 = fig.add_subplot(gs[0, 0])
    genes = df['Gene'].tolist()
    disruption = df['Disruption_Score_Max'].tolist()
    colors = plt.cm.viridis(np.array(disruption) / max(disruption))
    bars = ax1.barh(genes, disruption, color=colors, edgecolor='black')
    ax1.set_xlabel('3D Genome Disruption Score (|ΔContact|)')
    ax1.set_title('A. Variant Disruption Scores', fontweight='bold')
    ax1.axvline(x=np.median(disruption), color='red', linestyle='--', label='Median')
    ax1.legend()

    # Panel B: CADD vs Disruption scatter
    ax2 = fig.add_subplot(gs[0, 1])
    cadd_scores = df['CADD_Phred'].tolist()
    valid_mask = pd.notna(cadd_scores)
    if valid_mask.sum() > 0:
        scatter = ax2.scatter(
            np.array(disruption)[valid_mask],
            np.array(cadd_scores)[valid_mask],
            c=disruption, cmap='plasma', s=100, edgecolor='black'
        )
        for i, gene in enumerate(df['Gene'][valid_mask]):
            ax2.annotate(gene, (disruption[i], cadd_scores[i]),
                        xytext=(3, 3), textcoords='offset points', fontsize=8)
        ax2.set_xlabel('3D Disruption Score')
        ax2.set_ylabel('CADD Phred Score')
        plt.colorbar(scatter, ax=ax2, label='Disruption')
    else:
        ax2.text(0.5, 0.5, 'CADD scores not available', transform=ax2.transAxes,
                ha='center', va='center', fontsize=12)
    ax2.set_title('B. CADD vs Disruption', fontweight='bold')

    # Panel C: Ranking by disruption
    ax3 = fig.add_subplot(gs[1, :])
    rank_colors = ['#E74C3C' if i < 3 else '#3498DB' if i < 7 else '#2ECC71'
                  for i in range(len(df))]
    bars3 = ax3.bar(df['Gene'], df['Disruption_Score_Max'], color=rank_colors, edgecolor='black')
    ax3.set_xlabel('Gene (ranked by disruption)')
    ax3.set_ylabel('Disruption Score (max |ΔContact|)')
    ax3.set_title('C. AD Risk Variants Ranked by 3D Genome Disruption', fontweight='bold')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Add rank labels
    for i, (bar, rank) in enumerate(zip(bars3, df['Rank'])):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'#{int(rank)}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('Fine-Mapping of AD GWAS Variants\n3D Genome Disruption Analysis',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = os.path.join(FINE_MAPPING_DIR, "Fig6_Fine_Mapping_Analysis.png")
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Figure saved: {output_path}")

    return output_path


def create_summary_table(df):
    """Create summary results table."""
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.axis('off')

    columns = ['Rank', 'Gene', 'SNP', 'Chr', 'Position', 'Disruption\n(Max)',
              'Bayes\nFactor', 'CADD\nPhred', 'Pathway']

    data = []
    for _, row in df.iterrows():
        cadd = f"{row['CADD_Phred']:.1f}" if pd.notna(row['CADD_Phred']) else "N/A"
        data.append([
            int(row['Rank']),
            row['Gene'],
            row['SNP'],
            row['Chromosome'],
            f"{int(row['Position']):,}",
            f"{row['Disruption_Score_Max']:.6f}" if pd.notna(row['Disruption_Score_Max']) else "N/A",
            f"{row['Approx_BayesFactor']:.4f}" if pd.notna(row['Approx_BayesFactor']) else "N/A",
            cadd,
            row.get('Pathway', ''),
        ])

    table = ax.table(
        cellText=data,
        colLabels=columns,
        cellLoc='center',
        loc='center',
        colWidths=[0.06, 0.1, 0.12, 0.06, 0.1, 0.1, 0.1, 0.08, 0.15]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.5)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color='white', fontweight='bold')
            cell.set_facecolor('#2E86AB')
        elif row <= 3:
            cell.set_facecolor('#FFEB9C')
        elif row % 2 == 0:
            cell.set_facecolor('#F8F8F8')

    ax.set_title('Supplementary Table: Fine-Mapping Results',
                 fontsize=14, fontweight='bold', pad=20)

    output_path = os.path.join(FINE_MAPPING_DIR, "Table_FineMapping_Results.png")
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Table saved: {output_path}")

    return output_path


def main():
    print("=" * 70)
    print("Fine-Mapping Visualization")
    print("=" * 70)

    df = load_data()
    print(f"Loaded {len(df)} variants from fine-mapping results")

    create_manuscript_figure(df)
    create_summary_table(df)

    print("\n" + "=" * 70)
    print("Visualization complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
