"""
阿尔茨海默症 3D 基因组研究 - 扩展分析
分析额外的 AD GWAS 风险基因
"""

#!/usr/bin/env python3.13
"""
Extended AD GWAS Gene 3D Genome Analysis

Analyzes 10 additional AD GWAS risk genes beyond the primary set.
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
from scipy.signal import find_peaks

from alphagenome.models import dna_client
from alphagenome.data import genome

from config import (
    API_KEY, EXTENDED_AD_SNPS, EXTENDED_DIR,
    DEFAULT_CONTACT_MAP_CELL, LOOP_SCORE_THRESHOLD_PERCENTILE
)

def compute_insulation(contact_map, window=5):
    n = contact_map.shape[0]
    insulation = np.zeros(n)
    for i in range(window, n - window):
        local = contact_map[max(0,i-window):i, max(0,i-window):i]
        insulation[i] = np.mean(local)
    return insulation

def find_boundaries(insulation, distance=10, prominence=0.01):
    peaks, _ = find_peaks(-insulation, distance=distance, prominence=prominence)
    return peaks

def detect_loops(contact_map, min_distance=10, threshold_percentile=99):
    """
    Detect chromatin loops using statistical threshold.
    NO hard-coded count limit - returns all loops above the percentile threshold.
    """
    n = contact_map.shape[0]
    loop_mask = np.zeros_like(contact_map, dtype=float)

    for i in range(min_distance, n - min_distance):
        for j in range(i + min_distance, n - min_distance):
            local = contact_map[max(0, i-min_distance):i, max(0, j-min_distance):j+min_distance]
            if local.size > 0:
                expected = np.mean(local)
                if contact_map[i, j] > expected + 0.05:
                    loop_mask[i, j] = contact_map[i, j] - expected

    positive_scores = loop_mask[loop_mask > 0]
    if positive_scores.size == 0:
        return []

    threshold = np.percentile(positive_scores, threshold_percentile)
    peaks = np.where(loop_mask > threshold)

    loops = []
    seen = set()
    for i, j in zip(peaks[0], peaks[1]):
        if abs(i - j) >= min_distance:
            key = (i // 3, j // 3)
            if key not in seen:
                seen.add(key)
                loops.append({'x': i, 'y': j, 'score': float(loop_mask[i, j])})

    loops = sorted(loops, key=lambda x: x['score'], reverse=True)
    return loops

def analyze_gene(model, snp_info, output_dir):
    gene = snp_info['gene']
    rsid = snp_info['rsid']
    chrom = snp_info['chrom']
    pos = snp_info['pos']
    interval_center = snp_info['interval_center']
    ref = snp_info['ref']
    alt = snp_info['alt']
    
    print(f"\n[{gene}] 分析...")
    
    interval = genome.Interval(
        chromosome=chrom,
        start=interval_center - 500000,
        end=interval_center + 500000
    ).resize(dna_client.SEQUENCE_LENGTH_1MB)
    
    # Contact Map
    output = model.predict_interval(
        interval=interval,
        requested_outputs={dna_client.OutputType.CONTACT_MAPS},
        ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
    )
    
    cmap = output.contact_maps.values[:, :, 0]
    
    # TAD Analysis
    insulation = compute_insulation(cmap)
    boundaries = find_boundaries(insulation)
    
    n_bins = cmap.shape[0]
    snp_bin = int((pos - interval.start) / (interval.end - interval.start) * n_bins)
    distances = np.abs(boundaries - snp_bin)
    tad_dist = distances.min() * (interval.end - interval.start) / n_bins / 1000 if len(distances) > 0 else None
    
    # Loop Analysis
    loops = detect_loops(cmap, threshold_percentile=LOOP_SCORE_THRESHOLD_PERCENTILE)
    nearby_loops = sum(1 for l in loops if abs(l['x'] - snp_bin) < 20 or abs(l['y'] - snp_bin) < 20)
    
    # Variant Effect
    variant = genome.Variant(
        chromosome=chrom,
        position=pos,
        reference_bases=ref,
        alternate_bases=alt,
    )
    
    var_interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    
    variant_output = model.predict_variant(
        interval=var_interval,
        variant=variant,
        requested_outputs={dna_client.OutputType.CONTACT_MAPS},
        ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
    )
    
    contact_diff = variant_output.alternate.contact_maps - variant_output.reference.contact_maps
    
    # Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Contact Map
    ax1 = axes[0, 0]
    contact_log = np.log2(cmap + 0.01)
    im1 = ax1.imshow(contact_log, cmap='RdBu_r', vmin=-5, vmax=0, aspect='auto')
    ax1.axvline(x=snp_bin, color='yellow', linewidth=2)
    ax1.axhline(y=snp_bin, color='yellow', linewidth=2)
    ax1.set_title(f'{gene} Contact Map ({DEFAULT_CONTACT_MAP_CELL})')
    plt.colorbar(im1, ax=ax1, shrink=0.5, label='log2(Contact)')
    
    # Contact Diff
    ax2 = axes[0, 1]
    diff_values = contact_diff.values[:, :, 0]
    vmax = np.abs(diff_values).max()
    im2 = ax2.imshow(diff_values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax2.axvline(x=snp_bin, color='black', linewidth=2)
    ax2.axhline(y=snp_bin, color='black', linewidth=2)
    ax2.set_title(f'{gene} Contact Diff ({rsid} {ref}>{alt})')
    plt.colorbar(im2, ax=ax2, shrink=0.5, label='ΔContact')
    
    # Insulation
    ax3 = axes[1, 0]
    x_kb = np.arange(len(insulation)) * (interval.end - interval.start) / n_bins / 1000
    ax3.plot(x_kb, insulation, 'g-', linewidth=1.5)
    ax3.fill_between(x_kb, insulation, alpha=0.3, color='green')
    for b in boundaries:
        ax3.axvline(x=b * (interval.end - interval.start) / n_bins / 1000, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax3.axvline(x=snp_bin * (interval.end - interval.start) / n_bins / 1000, color='yellow', linewidth=2)
    ax3.set_title(f'Insulation Score (TADs: {len(boundaries)+1})')
    ax3.set_xlabel('Position (kb)')
    ax3.set_ylabel('Insulation')
    
    # Summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    summary = f"""
    Gene: {gene}
    GWAS SNP: {rsid}
    Position: {chrom}:{pos:,}
    Allele: {ref}>{alt}
    
    TAD Analysis:
    - Number of TADs: {len(boundaries)+1}
    - Distance to Boundary: {tad_dist:.1f} kb
    
    Loop Analysis:
    - Total Loops: {len(loops)}
    - Loops near SNP: {nearby_loops}
    
    Pathway: {snp_info['pathway']}
    Function: {snp_info['function']}
    """
    ax4.text(0.1, 0.9, summary, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, f"{gene}_{rsid}_analysis.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"  - TADs: {len(boundaries)+1}, Boundary dist: {tad_dist:.1f} kb, Loops near SNP: {nearby_loops}")
    print(f"  - 已保存: {output_path}")
    
    return {
        'gene': gene,
        'rsid': rsid,
        'n_tads': len(boundaries) + 1,
        'tad_dist_kb': tad_dist,
        'n_loops': len(loops),
        'nearby_loops': nearby_loops,
        'pathway': snp_info['pathway']
    }

def create_summary_plot(all_results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    genes = [r['gene'] for r in all_results]
    tad_dists = [r['tad_dist_kb'] for r in all_results]
    nearby_loops = [r['nearby_loops'] for r in all_results]
    
    # TAD Distance
    ax1 = axes[0]
    colors1 = ['#E74C3C' if d < 10 else '#3498DB' if d < 15 else '#2ECC71' for d in tad_dists]
    bars1 = ax1.barh(genes, tad_dists, color=colors1, edgecolor='black')
    ax1.axvline(x=10, color='red', linestyle='--', linewidth=2, label='High risk threshold (10kb)')
    ax1.axvline(x=20, color='blue', linestyle='--', linewidth=2, label='Medium risk (20kb)')
    ax1.set_xlabel('Distance to Nearest TAD Boundary (kb)')
    ax1.set_title('TAD Boundary Proximity Analysis')
    ax1.legend()
    
    for bar, d in zip(bars1, tad_dists):
        ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{d:.1f}kb', va='center')
    
    # Nearby Loops
    ax2 = axes[1]
    colors2 = ['#E74C3C' if l > 10 else '#F39C12' if l > 5 else '#2ECC71' for l in nearby_loops]
    bars2 = ax2.barh(genes, nearby_loops, color=colors2, edgecolor='black')
    ax2.axvline(x=10, color='red', linestyle='--', linewidth=2, label='High loop density (>10)')
    ax2.axvline(x=5, color='orange', linestyle='--', linewidth=2, label='Medium (5-10)')
    ax2.set_xlabel('Number of Loops Near SNP (<40kb)')
    ax2.set_title('Chromatin Loop Proximity Analysis')
    ax2.legend()
    
    for bar, l in zip(bars2, nearby_loops):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, str(l), va='center')
    
    plt.suptitle('Extended AD GWAS Genes - 3D Genome Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "extended_summary.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"汇总图已保存: {output_path}")
    
    return output_path

def main():
    print("=" * 70)
    print("扩展 AD GWAS 基因 3D 基因组分析")
    print("=" * 70)
    
    model = dna_client.create(API_KEY)
    print("客户端初始化成功!")
    
    print(f"\n分析 {len(EXTENDED_AD_SNPs)} 个扩展 AD GWAS 基因...")
    
    all_results = []
    
    for snp_info in EXTENDED_AD_SNPs:
        try:
            result = analyze_gene(model, snp_info, EXTENDED_DIR)
            all_results.append(result)
            time.sleep(2)
        except Exception as e:
            print(f"  错误: {e}")
    
    print("\n" + "=" * 70)
    print("创建汇总图...")
    print("=" * 70)
    
    create_summary_plot(all_results, EXTENDED_DIR)
    
    # 打印汇总表
    print("\n" + "=" * 70)
    print("扩展分析汇总")
    print("=" * 70)
    print(f"\n{'Gene':<10} {'GWAS SNP':<12} {'TADs':<6} {'Boundary (kb)':<15} {'Loops near SNP':<15} {'Pathway':<15}")
    print("-" * 80)
    for r in sorted(all_results, key=lambda x: x['tad_dist_kb'] if x['tad_dist_kb'] else 999):
        print(f"{r['gene']:<10} {r['rsid']:<12} {r['n_tads']:<6} {r['tad_dist_kb']:<15.1f} {r['nearby_loops']:<15} {r['pathway']:<15}")
    
    print(f"\n结果目录: {EXTENDED_DIR}")

if __name__ == "__main__":
    main()