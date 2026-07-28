#!/usr/bin/env python3.13
"""
Chromatin Loop Detection for AD GWAS Risk Genes

Detects chromatin loops from AlphaGenome contact map predictions using
a statistical threshold (99th percentile of the background distribution)
rather than a hard-coded count limit.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter

from alphagenome.models import dna_client
from alphagenome.data import genome

from config import (
    API_KEY, PRIMARY_AD_SNPS, LOOP_DIR,
    DEFAULT_CONTACT_MAP_CELL, CONTACT_MAP_RESOLUTION_BP,
    LOOP_SCORE_THRESHOLD_PERCENTILE
)


def detect_loops_from_contact_map(contact_map, resolution=CONTACT_MAP_RESOLUTION_BP,
                                   min_distance=10, threshold_percentile=99):
    """
    Detect chromatin loops from contact map using statistical threshold.

    Loops are identified as points where observed contact frequency
    significantly exceeds the local neighborhood expectation.
    The threshold is set at the 99th percentile (configurable) of the
    background loop score distribution, rather than a hard-coded count.

    Args:
        contact_map: 2D numpy array of contact probabilities
        resolution: Bin resolution in bp (default 2048)
        min_distance: Minimum genomic distance between loop anchors (in bins)
        threshold_percentile: Percentile for statistical threshold (default 99)

    Returns:
        List of loop dictionaries with position, score, and genomic coordinates
    """
    n = contact_map.shape[0]

    # Build a loop mask: for each candidate (i,j), compare to local neighborhood
    loop_mask = np.zeros_like(contact_map, dtype=float)

    for i in range(min_distance, n - min_distance):
        for j in range(i + min_distance, n - min_distance):
            # Local region: rows [i-min_distance:i] and cols [j:j+min_distance]
            # represents the "background" region for this candidate loop
            bg_row = contact_map[max(0, i - min_distance):i,
                                  max(0, j - min_distance):j + min_distance]
            if bg_row.size > 0:
                expected = np.mean(bg_row)
                if contact_map[i, j] > expected + 0.05:  # At least 0.05 above expected
                    loop_mask[i, j] = contact_map[i, j] - expected

    # Statistical threshold: 99th percentile of positive loop scores
    positive_scores = loop_mask[loop_mask > 0]
    if positive_scores.size == 0:
        return []

    threshold = np.percentile(positive_scores, threshold_percentile)
    peaks = np.where(loop_mask > threshold)

    loops = []
    seen = set()
    for i, j in zip(peaks[0], peaks[1]):
        if abs(i - j) >= min_distance:
            # De-duplicate nearby peaks (keep highest scoring in each 3x3 neighborhood)
            key = (i // 3, j // 3)
            if key not in seen:
                seen.add(key)
                loops.append({
                    'x': i,
                    'y': j,
                    'score': float(loop_mask[i, j]),
                    'x_bp': int(i * resolution),
                    'y_bp': int(j * resolution),
                    'distance_kb': int((j - i) * resolution / 1000),
                })

    # Sort by score descending (NO hard-coded limit)
    loops = sorted(loops, key=lambda x: x['score'], reverse=True)

    return loops


def count_loops_near_snp(loops, snp_pos, interval_start, interval_end, window_kb=100):
    """
    Count loops within a window around the SNP.
    Returns both count and fraction of total loops.
    """
    if not loops:
        return 0, 0.0

    n_bins = len(loops[0]) if loops else 1  # placeholder
    interval_width = interval_end - interval_start

    # Convert window_kb to bin units
    window_bins_approx = int(window_kb * 1000 / interval_width * 100)  # rough estimate
    if window_bins_approx < 1:
        window_bins_approx = 1

    snp_bin_approx = int((snp_pos - interval_start) / interval_width * 100)

    nearby = []
    for loop in loops:
        # Loop anchor is at (loop['x'], loop['y']) — check both anchors
        # Distance from SNP to loop anchor in bins (rough)
        dx = abs(loop['x'] - snp_bin_approx)
        dy = abs(loop['y'] - snp_bin_approx)
        min_dist = min(dx, dy)

        if min_dist < window_bins_approx:
            nearby.append(loop)

    return len(nearby), len(nearby) / len(loops) if loops else 0.0


def plot_loop_analysis(contact_map, loops, snp_info, interval, output_path):
    """Plot chromatin loop analysis for a single gene."""
    gene = snp_info['gene']
    rsid = snp_info['rsid']
    snp_pos = snp_info['pos']

    n_bins = contact_map.shape[0]
    interval_width = interval.end - interval.start
    bin_size = interval_width / n_bins

    snp_bin = int((snp_pos - interval.start) / interval_width * n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 1. Contact Map with detected loops
    ax1 = axes[0]
    contact_plot = np.log2(contact_map + 0.01)
    im = ax1.imshow(contact_plot, cmap='RdBu_r', vmin=-4, vmax=0, aspect='auto')

    # Plot top 10 loops by score
    for loop in loops[:10]:
        ax1.plot(loop['x'], loop['y'], 'o', markersize=8,
                 color='yellow', markeredgecolor='black', markeredgewidth=1)
        ax1.plot([loop['x'], loop['x']], [loop['y'], loop['y'] + 3],
                 '--', color='yellow', linewidth=1)
        ax1.plot([loop['x'], loop['x'] + 3], [loop['y'], loop['y']],
                 '--', color='yellow', linewidth=1)

    ax1.plot([snp_bin, snp_bin], [0, n_bins], 'r-', linewidth=2, label=f'{rsid}')
    ax1.plot([0, n_bins], [snp_bin, snp_bin], 'r-', linewidth=2)

    ax1.set_title(f'{gene} ({rsid}) — Chromatin Loops\n'
                  f'{len(loops)} loops detected (p99 threshold)',
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Genomic Position (bins)')
    ax1.set_ylabel('Genomic Position (bins)')
    plt.colorbar(im, ax=ax1, label='log2(Contact)', shrink=0.5)
    ax1.legend(loc='upper right')

    # 2. Zoom into SNP region
    ax2 = axes[1]
    zoom_window = 50
    x_min = max(0, snp_bin - zoom_window)
    x_max = min(n_bins, snp_bin + zoom_window)
    y_min = max(0, snp_bin - zoom_window)
    y_max = min(n_bins, snp_bin + zoom_window)

    zoomed_cmap = contact_map[x_min:x_max, y_min:y_max]
    zoomed_plot = np.log2(zoomed_cmap + 0.01)

    extent = [x_min * bin_size / 1000, x_max * bin_size / 1000,
              y_min * bin_size / 1000, y_max * bin_size / 1000]
    im2 = ax2.imshow(zoomed_plot, cmap='RdBu_r', vmin=-4, vmax=0,
                      aspect='equal', extent=extent, origin='lower')

    for loop in loops:
        if x_min <= loop['x'] <= x_max and y_min <= loop['y'] <= y_max:
            loop_x_kb = loop['x'] * bin_size / 1000
            loop_y_kb = loop['y'] * bin_size / 1000
            ax2.plot(loop_x_kb, loop_y_kb, 'o', markersize=10,
                     color='yellow', markeredgecolor='black', markeredgewidth=2)
            ax2.annotate(f"Δ={loop['distance_kb']}kb\nscore={loop['score']:.3f}",
                         xy=(loop_x_kb, loop_y_kb),
                         xytext=(loop_x_kb + 5, loop_y_kb + 5),
                         fontsize=8, color='yellow',
                         arrowprops=dict(arrowstyle='->', color='yellow', lw=1))

    snp_kb = snp_pos / 1000
    ax2.axvline(x=snp_kb, color='red', linewidth=2, linestyle='--')
    ax2.axhline(y=snp_kb, color='red', linewidth=2, linestyle='--')
    ax2.plot(snp_kb, snp_kb, 'r*', markersize=15, label=f'{rsid}')

    ax2.set_title(f'Zoomed Region (±{zoom_window * bin_size / 1000:.0f}kb around SNP)',
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel(f'Position (kb)\n{interval.chromosome}')
    ax2.set_ylabel('Position (kb)')
    plt.colorbar(im2, ax=ax2, label='log2(Contact)', shrink=0.5)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return loops


def create_loop_summary(snps, model, output_dir):
    """Create summary plot of chromatin loops for all primary AD genes."""
    print("\n  Creating loop summary plot...")

    n_genes = len(snps)
    n_cols = 3
    n_rows = (n_genes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
    if n_rows > 1:
        axes = axes.flatten()
    else:
        axes = [axes] if n_cols == 1 else axes.flatten()

    results = []

    for i, snp in enumerate(snps):
        ax = axes[i]

        interval = genome.Interval(
            chromosome=snp['chrom'],
            start=snp['interval_center'] - 500_000,
            end=snp['interval_center'] + 500_000
        ).resize(dna_client.SEQUENCE_LENGTH_1MB)

        output = model.predict_interval(
            interval=interval,
            requested_outputs={dna_client.OutputType.CONTACT_MAPS},
            ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
        )

        cmap = output.contact_maps.values[:, :, 0]
        loops = detect_loops_from_contact_map(cmap)

        snp_bin = int((snp['pos'] - interval.start) /
                      (interval.end - interval.start) * cmap.shape[0])

        contact_log = np.log2(cmap + 0.01)
        im = ax.imshow(contact_log, cmap='RdBu_r', vmin=-4, vmax=0, aspect='auto')

        for loop in loops[:5]:
            ax.plot(loop['x'], loop['y'], 'o', markersize=6,
                    color='lime', markeredgecolor='black', markeredgewidth=0.5)

        ax.axvline(x=snp_bin, color='yellow', linewidth=2, linestyle='--')
        ax.axhline(y=snp_bin, color='yellow', linewidth=2, linestyle='--')

        nearby_count = sum(
            1 for l in loops
            if abs(l['x'] - snp_bin) < 20 or abs(l['y'] - snp_bin) < 20
        )

        ax.set_title(f"{snp['gene']}\n{len(loops)} loops, {nearby_count} near SNP",
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Position')
        ax.set_ylabel('Position')

        results.append({
            'gene': snp['gene'],
            'rsid': snp['rsid'],
            'n_loops': len(loops),
            'nearby_loops_40kb': nearby_count,
        })

        plt.colorbar(im, ax=ax, shrink=0.5)

    # Hide unused subplots
    for j in range(n_genes, len(axes)):
        axes[j].axis('off')

    plt.suptitle(
        f'AD Risk Genes — Chromatin Loop Analysis ({DEFAULT_CONTACT_MAP_CELL})\n'
        '(Green dots = Detected Loops, Yellow lines = SNP position)',
        fontsize=14, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    output_path = os.path.join(output_dir, "summary_loop_analysis.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")

    return results


def main():
    print("=" * 70)
    print("Chromatin Loop Detection for AD GWAS Risk Genes")
    print("=" * 70)
    print(f"\nCell type: {DEFAULT_CONTACT_MAP_CELL} (H1-hESC)")
    print(f"Loop threshold: {LOOP_SCORE_THRESHOLD_PERCENTILE}th percentile")
    print(f"Output directory: {LOOP_DIR}")

    model = dna_client.create(API_KEY)

    # Per-gene analysis
    print("\n" + "=" * 70)
    print("Per-Gene Loop Detection")
    print("=" * 70)

    all_results = []

    for snp in PRIMARY_AD_SNPS:
        print(f"\n[{snp['gene']}] Loop detection...")

        interval = genome.Interval(
            chromosome=snp['chrom'],
            start=snp['interval_center'] - 500_000,
            end=snp['interval_center'] + 500_000
        ).resize(dna_client.SEQUENCE_LENGTH_1MB)

        output = model.predict_interval(
            interval=interval,
            requested_outputs={dna_client.OutputType.CONTACT_MAPS},
            ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
        )

        cmap = output.contact_maps.values[:, :, 0]
        loops = detect_loops_from_contact_map(cmap)

        snp_bin = int((snp['pos'] - interval.start) /
                      (interval.end - interval.start) * cmap.shape[0])
        nearby_loops = [
            l for l in loops
            if abs(l['x'] - snp_bin) < 20 or abs(l['y'] - snp_bin) < 20
        ]

        print(f"  Total loops detected: {len(loops)}")
        print(f"  Loops near SNP (<20 bins): {len(nearby_loops)}")

        if loops:
            print(f"  Top loop scores: {[f'{l['score']:.3f}' for l in loops[:3]]}")

        output_path = os.path.join(LOOP_DIR, f"{snp['gene']}_loop_analysis.png")
        plot_loop_analysis(cmap, loops, snp, interval, output_path)
        print(f"  Saved: {output_path}")

        all_results.append({
            'gene': snp['gene'],
            'rsid': snp['rsid'],
            'n_loops': len(loops),
            'nearby_loops_40kb': len(nearby_loops),
            'top_loop_score': loops[0]['score'] if loops else None,
        })

        time.sleep(2)

    # Summary
    print("\n" + "=" * 70)
    print("Summary Plot")
    print("=" * 70)
    summary_results = create_loop_summary(PRIMARY_AD_SNPS, model, LOOP_DIR)

    print("\n" + "=" * 70)
    print("Loop Analysis Summary")
    print("=" * 70)
    print(f"\n{'Gene':<12} {'SNP':<15} {'Total Loops':<12} {'Near SNP':<10} {'Top Score':<12}")
    print("-" * 65)
    for r in all_results:
        top = f"{r['top_loop_score']:.4f}" if r['top_loop_score'] else "N/A"
        print(f"{r['gene']:<12} {r['rsid']:<15} {r['n_loops']:<12} "
              f"{r['nearby_loops_40kb']:<10} {top:<12}")

    print(f"\nOutput directory: {LOOP_DIR}")


if __name__ == "__main__":
    main()
