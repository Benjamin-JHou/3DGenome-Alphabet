"""
阿尔茨海默症 TAD Boundary 分析 - 修复版
"""

#!/usr/bin/env python3.13
"""
TAD Boundary Analysis for AD GWAS Risk Genes

Analyzes Topologically Associating Domain (TAD) boundaries near AD risk variants.
Uses H1-hESC (EFO:0002791) as the best available cell type proxy.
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
import matplotlib.patches as patches
from scipy.signal import find_peaks

from alphagenome.models import dna_client
from alphagenome.data import genome

from config import (
    API_KEY, PRIMARY_AD_SNPS, TAD_DIR,
    DEFAULT_CONTACT_MAP_CELL, CONTACT_MAP_RESOLUTION_BP
)

def compute_insulation(contact_map, window=5):
    n = contact_map.shape[0]
    insulation = np.zeros(n)
    for i in range(window, n - window):
        local = contact_map[max(0, i-window):i, max(0, i-window):i]
        insulation[i] = np.mean(local)
    return insulation

def find_boundaries(insulation, distance=10, prominence=0.01):
    peaks, _ = find_peaks(-insulation, distance=distance, prominence=prominence)
    return peaks

def get_snp_boundary_distance(snp_pos, boundaries, interval, n_bins):
    """计算 SNP 到最近 TAD boundary 的距离"""
    snp_bin = int((snp_pos - interval.start) / (interval.end - interval.start) * n_bins)
    distances = np.abs(boundaries - snp_bin)
    if len(distances) == 0:
        return None, None
    nearest_idx = np.argmin(distances)
    distance_bins = distances[nearest_idx]
    bin_size_bp = (interval.end - interval.start) / n_bins
    distance_kb = distance_bins * bin_size_bp / 1000
    return distance_kb, nearest_idx

def plot_tad_with_snp(contact_map, insulation, boundaries, snp_info, interval, output_path):
    gene = snp_info['gene']
    rsid = snp_info['rsid']
    snp_pos = snp_info['pos']
    n_bins = contact_map.shape[0]
    interval_width = interval.end - interval.start
    bin_size = interval_width / n_bins
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), height_ratios=[3, 1, 1])
    
    # 1. Contact Map
    ax1 = axes[0]
    im = ax1.imshow(contact_map, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    
    snp_bin = int((snp_pos - interval.start) / interval_width * n_bins)
    
    for b in boundaries:
        ax1.axvline(x=b, color='red', linestyle='--', linewidth=1, alpha=0.8)
        ax1.axhline(y=b, color='red', linestyle='--', linewidth=1, alpha=0.8)
    
    ax1.axvline(x=snp_bin, color='yellow', linestyle='-', linewidth=2.5)
    ax1.axhline(y=snp_bin, color='yellow', linestyle='-', linewidth=2.5)
    
    ax1.set_title(f'{gene} ({rsid}) - TAD Structure Analysis\nContact Map with TAD Boundaries (red) and SNP (yellow)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Genomic Position')
    ax1.set_ylabel('Genomic Position')
    plt.colorbar(im, ax=ax1, label='Contact Probability', shrink=0.5)
    
    ticks = np.linspace(0, n_bins, 6)
    labels = [f'{int(interval.start + t/n_bins * interval_width):,}' for t in ticks]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, rotation=45)
    ax1.set_yticks(ticks)
    ax1.set_yticklabels(labels)
    
    # 2. Insulation Score
    ax2 = axes[1]
    x = np.arange(len(insulation))
    ax2.plot(x * bin_size / 1000, insulation, 'g-', linewidth=1.5)
    ax2.fill_between(x * bin_size / 1000, insulation, alpha=0.3, color='green')
    
    for b in boundaries:
        ax2.axvline(x=b * bin_size / 1000, color='red', linestyle='--', linewidth=1, alpha=0.7)
    
    ax2.axvline(x=snp_bin * bin_size / 1000, color='yellow', linestyle='-', linewidth=2, label=rsid)
    ax2.set_title('Insulation Score (Lower = Stronger Boundary)', fontsize=11)
    ax2.set_xlabel('Position (kb)')
    ax2.set_ylabel('Score')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # 3. TAD Structure
    ax3 = axes[2]
    
    tad_sizes = []
    prev = 0
    for b in boundaries:
        tad_sizes.append(b - prev)
        prev = b
    tad_sizes.append(n_bins - prev)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(tad_sizes)))
    current = 0
    
    for i, size in enumerate(tad_sizes):
        rect = patches.Rectangle((current * bin_size / 1000, 0.3), size * bin_size / 1000, 0.4,
                                  linewidth=1, edgecolor='black', facecolor=colors[i])
        ax3.add_patch(rect)
        
        if size * bin_size / 1000 > 20:
            mid = (current + size/2) * bin_size / 1000
            ax3.text(mid, 0.5, f'{size*bin_size/1000:.0f}kb', ha='center', va='center', fontsize=7)
        
        current += size
    
    ax3.axvline(x=snp_bin * bin_size / 1000, color='yellow', linestyle='-', linewidth=3)
    ax3.text(snp_bin * bin_size / 1000, 0.85, rsid, ha='center', va='bottom', fontsize=9, color='yellow', fontweight='bold')
    
    ax3.set_xlim(0, n_bins * bin_size / 1000)
    ax3.set_ylim(0, 1)
    ax3.set_title('TAD Structure', fontsize=11)
    ax3.set_xlabel('Position (kb)')
    ax3.set_yticks([])
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def create_summary_heatmap(ad_snps, cell_type, model, output_dir):
    genes = [s['gene'] for s in ad_snps]
    
    fig, axes = plt.subplots(len(genes), 2, figsize=(14, 3 * len(genes)))
    
    results = []
    
    for i, snp in enumerate(ad_snps):
        interval = genome.Interval(
            chromosome=snp['chrom'],
            start=snp['interval_center'] - 500000,
            end=snp['interval_center'] + 500000
        ).resize(dna_client.SEQUENCE_LENGTH_1MB)
        
        output = model.predict_interval(
            interval=interval,
            requested_outputs={dna_client.OutputType.CONTACT_MAPS},
            ontology_terms=[cell_type['term']],
        )
        
        cmap = output.contact_maps.values[:, :, 0]
        insulation = compute_insulation(cmap)
        boundaries = find_boundaries(insulation)
        
        dist_kb, _ = get_snp_boundary_distance(snp['pos'], boundaries, interval, cmap.shape[0])
        
        results.append({
            'gene': snp['gene'],
            'rsid': snp['rsid'],
            'n_tads': len(boundaries) + 1,
            'dist_kb': dist_kb
        })
        
        # Contact Map
        ax1 = axes[i, 0]
        n_bins = cmap.shape[0]
        snp_bin = int((snp['pos'] - interval.start) / (interval.end - interval.start) * n_bins)
        
        im = ax1.imshow(cmap, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        
        for b in boundaries:
            ax1.axvline(x=b, color='red', linestyle='-', linewidth=0.8, alpha=0.7)
            ax1.axhline(y=b, color='red', linestyle='-', linewidth=0.8, alpha=0.7)
        
        ax1.axvline(x=snp_bin, color='yellow', linestyle='-', linewidth=2)
        ax1.set_title(f"{snp['gene']} ({snp['rsid']}) - {cell_type['Name']}", fontsize=10, fontweight='bold')
        plt.colorbar(im, ax=ax1, shrink=0.5)
        
        # Insulation
        ax2 = axes[i, 1]
        x_kb = np.arange(len(insulation)) * (interval.end - interval.start) / n_bins / 1000
        ax2.plot(x_kb, insulation, 'g-', linewidth=1)
        ax2.fill_between(x_kb, insulation, alpha=0.3, color='green')
        
        for b in boundaries:
            ax2.axvline(x=b * (interval.end - interval.start) / n_bins / 1000, color='red', linestyle='-', linewidth=0.8, alpha=0.7)
        
        ax2.axvline(x=snp_bin * (interval.end - interval.start) / n_bins / 1000, color='yellow', linestyle='-', linewidth=2)
        
        dist_str = f"{dist_kb:.1f} kb" if dist_kb else "N/A"
        ax2.set_title(f"Insulation (TADs: {len(boundaries)+1}, SNP-boundary: {dist_str})", fontsize=9)
        ax2.set_xlabel('Position (kb)')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "summary_tad_comparison.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"已保存: {output_path}")
    
    return results

def create_results_table(results, output_dir):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('off')
    
    columns = ['Gene', 'GWAS SNP', 'Number of TADs', 'Distance to Nearest Boundary']
    data = []
    for r in results:
        dist_str = f"{r['dist_kb']:.1f} kb" if r['dist_kb'] else "N/A"
        data.append([r['gene'], r['rsid'], str(r['n_tads']), dist_str])
    
    table = ax.table(cellText=data, colLabels=columns, cellLoc='center', loc='center',
                      colColours=['#2E86AB'] * len(columns))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.5)
    
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color='white', fontweight='bold')
        elif col == 3:
            try:
                dist = float(data[row-1][3].replace(' kb', ''))
                if dist < 20:
                    cell.set_facecolor('#FFEB9C')
                else:
                    cell.set_facecolor('#C6EFCE')
            except:
                pass
    
    plt.title('AD Risk Genes - TAD Boundary Analysis Summary', fontsize=14, fontweight='bold', pad=20)
    
    output_path = os.path.join(output_dir, "summary_tad_table.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"已保存: {output_path}")

def main():
    print("=" * 70)
    print("TAD Boundary Analysis for AD GWAS Risk Genes")
    print("=" * 70)
    print(f"\nCell type: {DEFAULT_CONTACT_MAP_CELL} (H1-hESC)")

    model = dna_client.create(API_KEY)
    print("Client initialized!")

    print("\n" + "=" * 70)
    print("Phase 1: TAD Boundary Detection")
    print("=" * 70)

    for snp in PRIMARY_AD_SNPS:
        print(f"\n[{snp['gene']}] TAD Analysis...")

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
        insulation = compute_insulation(cmap)
        boundaries = find_boundaries(insulation)
        
        dist_kb, _ = get_snp_boundary_distance(snp['pos'], boundaries, interval, cmap.shape[0])
        
        print(f"  - TAD 数量: {len(boundaries) + 1}")
        print(f"  - SNP 与最近 boundary 距离: {dist_kb:.1f} kb" if dist_kb else "  - SNP 与最近 boundary 距离: N/A")
        
        output_path = os.path.join(TAD_DIR, f"{snp['gene']}_TAD_analysis.png")
        plot_tad_with_snp(cmap, insulation, boundaries, snp, interval, output_path)
        print(f"  - 已保存: {output_path}")
        
        time.sleep(2)
    
    print("\n" + "=" * 70)
    print("Phase 2: 汇总图")
    print("=" * 70)
    
    results = create_summary_heatmap(PRIMARY_AD_SNPS, {"Name": "H1-hESC", "term": DEFAULT_CONTACT_MAP_CELL}, model, TAD_DIR)
    create_results_table(results, TAD_DIR)
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)
    print(f"\n结果目录: {TAD_DIR}")
    
    print("\n生成的文件:")
    for f in sorted(os.listdir(TAD_DIR)):
        if f.endswith('.png'):
            size = os.path.getsize(os.path.join(TAD_DIR, f)) / 1024
            print(f"  - {f} ({size:.1f} KB)")

if __name__ == "__main__":
    main()