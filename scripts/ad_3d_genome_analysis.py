#!/usr/bin/env python3.13
"""
AD 3D Genome Analysis

Main pipeline for analyzing 3D chromatin architecture of AD risk genes
using AlphaGenome deep learning predictions.

This script:
1. Predicts contact maps for AD risk genes using H1-hESC (best available proxy)
2. Analyzes variant effects (REF vs ALT allele contact maps)
3. Performs multi-omics analysis using real brain ontology terms
4. Generates publication-quality figures

Contact Maps: Use H1-hESC (EFO:0002791) as no brain contact maps are available
Multi-omics: Use real brain ontology terms (UBERON:0000955, CL terms) where supported
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
from alphagenome.models import dna_client
from alphagenome.data import genome
from alphagenome.visualization import plot_components

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import (
    API_KEY, PRIMARY_AD_SNPS, FIGURES_DIR,
    DEFAULT_CONTACT_MAP_CELL, DEFAULT_MULTI_OMICS_CELL,
    MULTI_OMICS_CELL_TYPES, CONTACT_MAP_RESOLUTION_BP
)


def analyze_contact_map(model, snp_info, output_dir):
    """Predict and analyze contact map for a single gene."""
    gene = snp_info['gene']
    rsid = snp_info['rsid']
    chrom = snp_info['chrom']
    pos = snp_info['pos']
    ref = snp_info['ref']
    alt = snp_info['alt']
    interval_center = snp_info['interval_center']

    print(f"\n  [{gene}] Contact Map Analysis...")

    interval = genome.Interval(
        chromosome=chrom,
        start=interval_center - 500_000,
        end=interval_center + 500_000
    ).resize(dna_client.SEQUENCE_LENGTH_1MB)

    # Contact Maps: Use H1-hESC (EFO:0002791)
    # Multi-omics: Use brain (UBERON:0000955)
    contact_output = model.predict_interval(
        interval=interval,
        requested_outputs={dna_client.OutputType.CONTACT_MAPS},
        ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
    )

    contact_map = contact_output.contact_maps

    # Variant effect analysis
    variant = genome.Variant(
        chromosome=chrom,
        position=pos,
        reference_bases=ref,
        alternate_bases=alt,
    )

    variant_output = model.predict_variant(
        interval=interval,
        variant=variant,
        requested_outputs={dna_client.OutputType.CONTACT_MAPS},
        ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
    )

    diff_map = variant_output.alternate.contact_maps - variant_output.reference.contact_maps

    # Plot contact map
    fig = contact_output.visualize_contact_map(track_index=0)
    output_path = os.path.join(output_dir, f"{gene}_contact_map.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"    Contact map saved: {output_path}")

    # Compute disruption metrics
    diff_array = diff_map.values[:, :, 0]
    snp_idx = (pos - interval.start) // CONTACT_MAP_RESOLUTION_BP

    window = 10
    start_idx = max(0, snp_idx - window)
    end_idx = min(diff_array.shape[0], snp_idx + window + 1)
    local_diff = diff_array[start_idx:end_idx, start_idx:end_idx]

    return {
        'gene': gene,
        'rsid': rsid,
        'disruption_mean': float(np.abs(local_diff).mean()),
        'disruption_max': float(np.abs(diff_array).max()),
    }


def analyze_multi_omics(model, snp_info, output_dir):
    """Analyze multi-omics outputs (RNA-seq, ATAC, ChIP, Splice) using brain terms."""
    gene = snp_info['gene']
    rsid = snp_info['rsid']
    chrom = snp_info['chrom']
    pos = snp_info['pos']
    interval_center = snp_info['interval_center']

    print(f"  [{gene}] Multi-Omics Analysis (brain ontology)...")

    interval = genome.Interval(
        chromosome=chrom,
        start=interval_center - 500_000,
        end=interval_center + 500_000
    ).resize(dna_client.SEQUENCE_LENGTH_1MB)

    # Use real brain ontology term
    multiomics_output = model.predict_interval(
        interval=interval,
        requested_outputs={
            dna_client.OutputType.RNA_SEQ,
            dna_client.OutputType.ATAC,
            dna_client.OutputType.CHIP_HISTONE,
            dna_client.OutputType.SPLICE_JUNCTIONS,
        },
        ontology_terms=[DEFAULT_MULTI_OMICS_CELL],  # UBERON:0000955 (brain)
    )

    # Visualize tracks
    fig = multiomics_output.visualize_tracks(track_indices=[0, 1, 2])
    output_path = os.path.join(output_dir, f"{gene}_multiomics_tracks.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"    Multi-omics tracks saved: {output_path}")

    return multiomics_output


def main():
    print("=" * 70)
    print("3D Genome Architecture Analysis for AD Risk Genes")
    print("=" * 70)
    print(f"\nContact Map cell type: {DEFAULT_CONTACT_MAP_CELL} (H1-hESC)")
    print(f"Multi-omics cell type: {DEFAULT_MULTI_OMICS_CELL} (Brain)")
    print(f"Output directory: {FIGURES_DIR}")

    model = dna_client.create(API_KEY)

    all_results = []

    for snp_info in PRIMARY_AD_SNPS:
        gene = snp_info['gene']
        print(f"\n{'='*50}")
        print(f"Analyzing: {gene} ({snp_info['rsid']})")
        print(f"{'='*50}")

        try:
            # Contact map + variant effect
            contact_result = analyze_contact_map(model, snp_info, FIGURES_DIR)
            all_results.append(contact_result)

            # Multi-omics with brain ontology
            multiomics_result = analyze_multi_omics(model, snp_info, FIGURES_DIR)

        except Exception as e:
            print(f"  ERROR for {gene}: {e}")
            import traceback
            traceback.print_exc()

        time.sleep(1)

    # Print summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"\n{'Gene':<12} {'RSID':<15} {'Disruption Mean':<18} {'Disruption Max':<18}")
    print("-" * 65)
    for r in sorted(all_results, key=lambda x: x['disruption_max'], reverse=True):
        print(f"{r['gene']:<12} {r['rsid']:<15} {r['disruption_mean']:<18.6f} {r['disruption_max']:<18.6f}")

    print(f"\nTop 3 disruptors: {[r['gene'] for r in sorted(all_results, key=lambda x: x['disruption_max'], reverse=True)[:3]]}")


if __name__ == "__main__":
    main()
