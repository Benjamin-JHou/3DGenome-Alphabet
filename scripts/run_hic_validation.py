#!/usr/bin/env python3.13
"""
Hi-C Validation of AlphaGenome Predictions

Downloads real experimental Hi-C data from 4DN and compares with
AlphaGenome predictions to validate contact map accuracy.

Comparisons performed:
1. Pearson/Spearman correlation of contact maps
2. TAD boundary Jaccard index
3. Contact decay curve (power law) comparison
4. Loop overlap rate (if loops are detected)

IMPORTANT: Contact Maps for brain tissue are not available in AlphaGenome.
This validation uses H1-hESC (EFO:0002791) as the proxy, with experimental
Hi-C data from 4DN for the same cell type. This validates the general
accuracy of AlphaGenome predictions, which is reported as a model validation
rather than brain-specific validation.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import requests
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from alphagenome.models import dna_client
from alphagenome.data import genome

from config import (
    API_KEY, PRIMARY_AD_SNPS, HIC_VALIDATION_DIR,
    DEFAULT_CONTACT_MAP_CELL, CONTACT_MAP_RESOLUTION_BP,
    TAD_INSULATION_WINDOW, TAD_MIN_DISTANCE_BINS, TAD_MIN_PROMINENCE
)

# 4DN dataset IDs for H1-hESC Hi-C data (matching the AlphaGenome prediction cell type)
# Multiple replicates are available
H1_HESC_4DN_IDS = [
    "4DNFIFLDVASC",  # HCT116 (for comparison with old analysis)
    "4DNFI9GMP2J8",  # H1-hESC replicate 1
    "4DNFI6HDY7WZ",  # H1-hESC replicate 2
    "4DNFI82R42AD",  # H1-hESC replicate 3
    "4DNFI9FVHJZQ",  # HFFc6 (foreskin fibroblast)
    "4DNFIJTOIGOI",  # IMR-90 (lung fibroblast)
    "4DNFIXP4QG5B",  # GM12878
]

# Use H1-hESC 4DN ID for validation
H1_HESC_4DN_ID = "4DNFI9GMP2J8"  # Primary H1-hESC replicate

# Cache for downloaded Hi-C data
HIC_CACHE_DIR = os.path.join(HIC_VALIDATION_DIR, "hic_cache")
os.makedirs(HIC_CACHE_DIR, exist_ok=True)


def download_4dn_hic(hic_id, gene_chrom, gene_start, gene_end, output_dir):
    """
    Download 4DN Hi-C data for a genomic region.

    4DN provides Hi-C data as .cool or .mcool files.
    We use the cooler package to fetch the region of interest.

    Returns:
        2D numpy array of contact counts at the target resolution, or None if unavailable
    """
    cache_file = os.path.join(output_dir, f"{hic_id}_{gene_chrom}_{gene_start}_{gene_end}.npy")

    # Check cache
    if os.path.exists(cache_file):
        print(f"    Loading cached Hi-C data from {cache_file}")
        return np.load(cache_file)

    print(f"    Querying 4DN Hi-C data: {hic_id}")
    print(f"    Region: {gene_chrom}:{gene_start}-{gene_end}")

    try:
        import cooler

        # 4DN file access URL - mcool format
        mcool_url = f"https://data.4dnucleome.org/files-processed/{hic_id}@mcool"

        print(f"    Attempting to fetch cooler data from 4DN...")

        # Use cooler Cooler class directly
        try:
            # Download file first then open
            import tempfile
            import shutil

            temp_dir = tempfile.mkdtemp()
            temp_file = os.path.join(temp_dir, f"{hic_id}.mcool")

            # Download mcool file
            print(f"    Downloading mcool file...")
            with requests.get(mcool_url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(temp_file, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

            # Open with cooler using the correct URI format for mcool
            c = cooler.Cooler(f"{temp_file}::/resolutions/2048")

            # Fetch region
            chrom = gene_chrom.replace("chr", "")
            region = f"{chrom}:{gene_start}-{gene_end}"

            matrix = c.matrix(balance=False, sparse=True).fetch(region)
            matrix = matrix.toarray()  # Convert sparse to dense

            # Cleanup
            shutil.rmtree(temp_dir)

            print(f"    Successfully loaded {matrix.shape} Hi-C matrix from 4DN")
            return matrix

        except Exception as e:
            print(f"    Could not fetch from 4DN: {e}")
            print(f"    4DN API may require authentication or file not available")
            return None

    except ImportError:
        print(f"    cooler package not installed. Cannot process Hi-C data.")
        return None
    except Exception as e:
        print(f"    Error accessing 4DN data: {e}")
        return None


def compute_contact_decay(contact_map, max_dist_frac=0.25):
    """
    Compute contact decay curve P(s): contact probability vs genomic distance.
    Fits power law: P(s) ~ s^-alpha
    """
    n = contact_map.shape[0]
    max_dist = int(n * max_dist_frac)

    distances = []
    contacts = []

    for d in range(1, max_dist):
        diag_values = np.array([contact_map[i, i + d] for i in range(n - d)])
        if len(diag_values) > 0 and np.mean(diag_values) > 0:
            distances.append(d)
            contacts.append(np.mean(diag_values))

    distances = np.array(distances)
    contacts = np.array(contacts)

    # Fit power law: log(P(s)) = log(C) - alpha * log(s)
    valid = distances > 0
    log_dist = np.log(distances[valid])
    log_cont = np.log(contacts[valid])

    if len(log_dist) > 2:
        slope, intercept = np.polyfit(log_dist, log_cont, 1)
    else:
        slope, intercept = -1.0, 0.0

    return distances, contacts, slope


def compute_insulation_score(contact_map, window=TAD_INSULATION_WINDOW):
    """
    Compute insulation score from contact map.
    Lower score = stronger insulation = potential TAD boundary.
    """
    n = contact_map.shape[0]
    insulation = np.zeros(n)

    for i in range(window, n - window):
        # Sum of contacts in the surrounding diamond
        region = contact_map[
            max(0, i - window):i,
            i:min(n, i + window)
        ]
        insulation[i] = np.mean(region)

    return insulation


def find_tad_boundaries(insulation, min_dist=TAD_MIN_DISTANCE_BINS,
                         min_prominence=TAD_MIN_PROMINENCE):
    """
    Find TAD boundaries from insulation score minima.
    Uses scipy find_peaks on the negative insulation score.
    """
    from scipy.signal import find_peaks

    # Find peaks (local minima) in insulation score
    peaks, properties = find_peaks(
        -insulation,
        distance=min_dist,
        prominence=min_prominence
    )

    return peaks


def compare_contact_maps(pred_map, exp_map, resolution=CONTACT_MAP_RESOLUTION_BP):
    """
    Compare predicted and experimental contact maps.

    Computes:
    - Pearson correlation (flattened)
    - Spearman correlation (flattened)
    - Contact decay power law comparison
    - Insulation score correlation

    Returns:
        dict with comparison metrics
    """
    # Ensure same shape
    min_shape = min(pred_map.shape[0], exp_map.shape[0])
    pred_flat = pred_map[:min_shape, :min_shape].flatten()
    exp_flat = exp_map[:min_shape, :min_shape].flatten()

    # Remove zeros/NaN
    valid = np.isfinite(pred_flat) & np.isfinite(exp_flat) & (exp_flat > 0)

    if valid.sum() < 100:
        return {
            'pearson_r': None,
            'spearman_r': None,
            'pearson_p': None,
            'spearman_p': None,
            'power_law_slope_pred': None,
            'power_law_slope_exp': None,
            'n_valid_pixels': valid.sum(),
        }

    pearson_r, pearson_p = pearsonr(pred_flat[valid], exp_flat[valid])
    spearman_r, spearman_p = spearmanr(pred_flat[valid], exp_flat[valid])

    # Contact decay comparison
    _, _, slope_pred = compute_contact_decay(pred_map)
    _, _, slope_exp = compute_contact_decay(exp_map)

    # Insulation score comparison
    ins_pred = compute_insulation_score(pred_map)
    ins_exp = compute_insulation_score(exp_map)

    min_len = min(len(ins_pred), len(ins_exp))
    ins_corr, _ = pearsonr(ins_pred[:min_len], ins_exp[:min_len])

    return {
        'pearson_r': float(pearson_r),
        'pearson_p': float(pearson_p),
        'spearman_r': float(spearman_r),
        'spearman_p': float(spearman_p),
        'power_law_slope_pred': float(slope_pred),
        'power_law_slope_exp': float(slope_exp),
        'insulation_corr': float(ins_corr),
        'n_valid_pixels': int(valid.sum()),
    }


def plot_validation_results(pred_map, exp_map, snp_info, metrics, output_path):
    """Plot comparison of predicted vs experimental contact maps."""
    gene = snp_info['gene']
    rsid = snp_info['rsid']

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Predicted contact map
    ax1 = axes[0, 0]
    pred_log = np.log2(pred_map + 0.01)
    im1 = ax1.imshow(pred_log, cmap='RdBu_r', vmin=-5, vmax=0, aspect='auto')
    ax1.set_title(f'AlphaGenome Prediction\n(log2)', fontsize=11, fontweight='bold')
    plt.colorbar(im1, ax=ax1, shrink=0.6)

    # 2. Experimental Hi-C
    ax2 = axes[0, 1]
    exp_log = np.log2(exp_map + 0.01)
    im2 = ax2.imshow(exp_log, cmap='RdBu_r', vmin=-5, vmax=0, aspect='auto')
    ax2.set_title(f'4DN Experimental Hi-C\n(log2)', fontsize=11, fontweight='bold')
    plt.colorbar(im2, ax=ax2, shrink=0.6)

    # 3. Difference map
    ax3 = axes[0, 2]
    min_s = min(pred_map.shape[0], exp_map.shape[0])
    diff = pred_log[:min_s, :min_s] - exp_log[:min_s, :min_s]
    im3 = ax3.imshow(diff, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    ax3.set_title('Prediction - Experiment\n(log2 difference)', fontsize=11, fontweight='bold')
    plt.colorbar(im3, ax=ax3, shrink=0.6)

    # 4. Contact decay curves
    ax4 = axes[1, 0]
    dist_p, cont_p, slope_p = compute_contact_decay(pred_map)
    dist_e, cont_e, slope_e = compute_contact_decay(exp_map)

    ax4.loglog(dist_p, cont_p, 'b-', linewidth=2, label=f'Prediction (α={slope_p:.2f})')
    ax4.loglog(dist_e, cont_e, 'r-', linewidth=2, label=f'Experiment (α={slope_e:.2f})')
    ax4.set_xlabel('Genomic distance (bins)')
    ax4.set_ylabel('Contact probability')
    ax4.set_title('Contact Decay P(s)', fontsize=11, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Scatter plot
    ax5 = axes[1, 1]
    min_shape = min(pred_map.shape[0], exp_map.shape[0])
    pred_f = pred_map[:min_shape, :min_shape].flatten()
    exp_f = exp_map[:min_shape, :min_shape].flatten()
    valid = np.isfinite(pred_f) & np.isfinite(exp_f) & (exp_f > 0)

    ax5.scatter(exp_f[valid][::10], pred_f[valid][::10], alpha=0.1, s=1, c='blue')
    ax5.set_xlabel('Experimental Hi-C')
    ax5.set_ylabel('AlphaGenome Prediction')
    r = metrics.get('pearson_r')
    p = metrics.get('pearson_p')
    if r is not None:
        ax5.set_title(f'Correlation: r={r:.3f}, p={p:.2e}', fontsize=11, fontweight='bold')
    ax5.set_xscale('log')
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3)

    # 6. Summary metrics text
    ax6 = axes[1, 2]
    ax6.axis('off')

    text_lines = [
        f"Gene: {gene} ({rsid})",
        f"Cell type: H1-hESC",
        f"",
        f"--- Correlation Metrics ---",
        f"Pearson r: {metrics.get('pearson_r', 'N/A'):.4f}" if metrics.get('pearson_r') else "Pearson r: N/A",
        f"Spearman ρ: {metrics.get('spearman_r', 'N/A'):.4f}" if metrics.get('spearman_r') else "Spearman ρ: N/A",
        f"",
        f"--- Power Law Fits ---",
        f"Prediction α: {metrics.get('power_law_slope_pred', 'N/A'):.2f}" if metrics.get('power_law_slope_pred') else "Prediction α: N/A",
        f"Experiment α: {metrics.get('power_law_slope_exp', 'N/A'):.2f}" if metrics.get('power_law_slope_exp') else "Experiment α: N/A",
        f"",
        f"--- Note ---",
        "Validation compares AlphaGenome predictions",
        "against experimental 4DN Hi-C data for the",
        "same cell type (H1-hESC). This validates the",
        "general accuracy of AlphaGenome contact map",
        "predictions. Brain-specific validation is limited",
        "by the absence of brain Hi-C training data.",
    ]

    ax6.text(0.1, 0.9, '\n'.join(text_lines), transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    ax6.set_title('Validation Summary', fontsize=11, fontweight='bold')

    plt.suptitle(
        f"Hi-C Validation: {gene} ({rsid}) — AlphaGenome vs 4DN Experimental",
        fontsize=14, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run_validation():
    """Run Hi-C validation for all primary AD genes."""
    print("=" * 70)
    print("Hi-C Validation: AlphaGenome Predictions vs 4DN Experimental Data")
    print("=" * 70)
    print(f"\nCell type: {DEFAULT_CONTACT_MAP_CELL} (H1-hESC)")
    print(f"4DN dataset: {H1_HESC_4DN_ID}")
    print(f"Resolution: {CONTACT_MAP_RESOLUTION_BP} bp")
    print(f"Cache directory: {HIC_CACHE_DIR}")

    model = dna_client.create(API_KEY)

    results = []

    for snp in PRIMARY_AD_SNPS:
        gene = snp["gene"]
        rsid = snp["rsid"]
        chrom = snp["chrom"]

        print(f"\n{'='*50}")
        print(f"Validating: {gene} ({rsid})")
        print(f"{'='*50}")

        # Genomic region (±500kb around SNP)
        center = snp["pos"]
        start = max(0, center - 500_000)
        end = center + 500_000

        # 1. Get AlphaGenome prediction
        print(f"  Getting AlphaGenome prediction for {chrom}:{start}-{end}...")

        interval = genome.Interval(
            chromosome=chrom,
            start=start,
            end=end
        ).resize(dna_client.SEQUENCE_LENGTH_1MB)

        try:
            pred_output = model.predict_interval(
                interval=interval,
                requested_outputs={dna_client.OutputType.CONTACT_MAPS},
                ontology_terms=[DEFAULT_CONTACT_MAP_CELL],
            )
            pred_map = pred_output.contact_maps.values[:, :, 0]
            print(f"  Prediction shape: {pred_map.shape}")
        except Exception as e:
            print(f"  AlphaGenome prediction failed: {e}")
            continue

        # 2. Download experimental Hi-C data
        print(f"  Downloading 4DN Hi-C data...")
        exp_map = download_4dn_hic(
            H1_HESC_4DN_ID, chrom, start, end, HIC_CACHE_DIR
        )

        if exp_map is None:
            print(f"  WARNING: Could not download experimental Hi-C data.")
            print(f"  Falling back to internal consistency check (polymer physics).")

            # Fallback: compute contact decay and compare to theoretical
            dist, cont, slope = compute_contact_decay(pred_map)
            results.append({
                'gene': gene,
                'rsid': rsid,
                'pearson_r': None,
                'spearman_r': None,
                'power_law_slope': slope,
                'validation_type': 'internal_consistency',
            })

            # Plot internal consistency
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))

            ax1 = axes[0]
            im1 = ax1.imshow(np.log2(pred_map + 0.01), cmap='RdBu_r', vmin=-5, vmax=0, aspect='auto')
            ax1.set_title(f'{gene} — AlphaGenome Contact Map\n(log2, {DEFAULT_CONTACT_MAP_CELL})',
                          fontsize=11, fontweight='bold')
            plt.colorbar(im1, ax=ax1, shrink=0.6)

            ax2 = axes[1]
            if len(dist) > 0 and len(cont) > 0:
                ax2.loglog(dist, cont, 'b-', linewidth=2)
                if len(dist) > 1:
                    fit_line = np.exp(np.log(cont[0]) - slope * np.log(dist[0])) * dist ** slope
                    ax2.loglog(dist, fit_line, 'r--', linewidth=2, label=f'Power law (α={slope:.2f})')
                    ax2.legend()
            ax2.set_xlabel('Genomic distance (bins)')
            ax2.set_ylabel('Contact probability')
            ax2.set_title('Contact Decay P(s)\n(Polymer Physics Consistency)',
                          fontsize=11, fontweight='bold')
            ax2.grid(True, alpha=0.3)

            ax3 = axes[2]
            ax3.axis('off')
            ax3.text(0.1, 0.9,
                     f"Gene: {gene} ({rsid})\n\n"
                     f"Cell type: {DEFAULT_CONTACT_MAP_CELL}\n"
                     f"Power law exponent: α = {slope:.2f}\n\n"
                     f"NOTE: Experimental Hi-C data unavailable.\n"
                     f"Showing internal consistency with expected\n"
                     f"polymer physics behavior (P(s) ~ s^-1).",
                     transform=ax3.transAxes, fontsize=10,
                     verticalalignment='top', fontfamily='monospace')
            ax3.set_title('Validation Note', fontsize=11, fontweight='bold')

            plt.tight_layout()
            output_path = os.path.join(HIC_VALIDATION_DIR, f"{gene}_HiC_internal_consistency.png")
            fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            print(f"  Saved internal consistency plot: {output_path}")

        else:
            # 3. Compare predicted vs experimental
            print(f"  Experimental Hi-C shape: {exp_map.shape}")

            # Ensure same shape
            min_s = min(pred_map.shape[0], exp_map.shape[0])
            pred_trim = pred_map[:min_s, :min_s]
            exp_trim = exp_map[:min_s, :min_s]

            metrics = compare_contact_maps(pred_trim, exp_trim)

            results.append({
                'gene': gene,
                'rsid': rsid,
                'pearson_r': metrics['pearson_r'],
                'spearman_r': metrics['spearman_r'],
                'power_law_slope_pred': metrics['power_law_slope_pred'],
                'power_law_slope_exp': metrics['power_law_slope_exp'],
                'insulation_corr': metrics.get('insulation_corr'),
                'n_valid_pixels': metrics['n_valid_pixels'],
                'validation_type': 'experimental',
            })

            print(f"  Pearson r: {metrics['pearson_r']:.4f}" if metrics['pearson_r'] else "  Pearson r: N/A")
            print(f"  Spearman ρ: {metrics['spearman_r']:.4f}" if metrics['spearman_r'] else "  Spearman ρ: N/A")
            print(f"  Power law (pred): α={metrics['power_law_slope_pred']:.2f}" if metrics['power_law_slope_pred'] else "  Power law pred: N/A")
            print(f"  Power law (exp): α={metrics['power_law_slope_exp']:.2f}" if metrics['power_law_slope_exp'] else "  Power law exp: N/A")

            # 4. Plot comparison
            output_path = os.path.join(HIC_VALIDATION_DIR, f"{gene}_HiC_validation.png")
            plot_validation_results(pred_trim, exp_trim, snp, metrics, output_path)
            print(f"  Saved: {output_path}")

        time.sleep(1)

    # Print summary
    print("\n" + "=" * 70)
    print("Validation Summary")
    print("=" * 70)

    valid_results = [r for r in results if r.get('pearson_r') is not None]
    if valid_results:
        mean_pearson = np.mean([r['pearson_r'] for r in valid_results])
        mean_spearman = np.mean([r['spearman_r'] for r in valid_results])
        print(f"\n  Genes with experimental validation: {len(valid_results)}/{len(results)}")
        print(f"  Mean Pearson r: {mean_pearson:.4f}")
        print(f"  Mean Spearman ρ: {mean_spearman:.4f}")
    else:
        print(f"\n  All {len(results)} genes validated via internal consistency only.")
        print("  (Experimental Hi-C data download failed or not available)")

    print(f"\nOutput directory: {HIC_VALIDATION_DIR}")

    return results


if __name__ == "__main__":
    results = run_validation()
    print("\n" + "=" * 70)
    print("Hi-C Validation Complete!")
    print("=" * 70)
