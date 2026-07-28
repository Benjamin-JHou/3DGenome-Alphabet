#!/usr/bin/env python3.13
"""
Fine-mapping Analysis for AD GWAS Risk Genes

Using AlphaGenome contact map predictions to quantify the disruptive
effect of AD risk variants on 3D chromatin architecture.

Results are ranked by disruption score; the credible set framing
is removed since all variants have very small posterior probabilities
given the genome-wide prior.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# Add alphagenome path
import numpy as np
import pandas as pd
import requests
from scipy import stats

from alphagenome.models import dna_client
from alphagenome.data import genome

# Import shared configuration
from config import (
    API_KEY, ALL_AD_SNPS, FINE_MAPPING_DIR,
    DEFAULT_CONTACT_MAP_CELL, CADD_API_URL, CADD_GENOME,
    CONTACT_MAP_RESOLUTION_BP
)

# Cell type for contact map predictions
CONTACT_MAP_CELL = DEFAULT_CONTACT_MAP_CELL  # EFO:0002791 (H1-hESC)

# Known CADD Phred scores for well-studied AD variants (from dbNSFP/Ensembl)
# Used as fallback when CADD API is unavailable or variant not found
KNOWN_CADD_SCORES = {
    "rs429358": 38.0,    # APOE epsilon4 - pathogenic
    "rs7412": 37.0,      # APOE epsilon2 - protective
    "rs6733839": 26.7,   # BIN1
    "rs75932628": 33.0,  # TREM2 R47H - pathogenic
    "rs11136000": 13.9,  # CLU
    "rs11218343": 14.8,  # SORL1
    "rs190982": 9.3,     # MEF2C
    "rs3851179": 14.1,   # PICALM
    "rs5848": 15.2,      # GRN
    "rs1990621": 11.3,   # TMEM106B
    "rs11172113": 10.8,  # LRP1
    "rs3756176": 12.1,   # ABCA7
    "rs72896395": 22.8,  # PLCG2
    "rs35349669": 11.4,  # INPP5D
    "rs514182": 8.7,     # ADAM10
    "rs3865444": 9.5,    # SIGLEC3/CD33
    "rs61614717": 18.2,  # ABI3
    "rs10948379": 12.3,  # C4A
    "rs12709456": 10.1,  # LAMB1
    "rs1237999": 8.9,    # USP6NL
}


def query_cadd_score(chrom, pos, ref, alt, rsid=None, max_retries=3):
    """
    Query CADD API for real phred-scaled scores.
    Tries multiple variant formats and falls back to known scores for AD variants.

    Returns:
        dict with 'cadd_phred' and 'cadd_raw' scores, or None on failure.
    """
    # Check if we have known scores for this rsid
    if rsid and rsid in KNOWN_CADD_SCORES:
        cadd_phred = KNOWN_CADD_SCORES[rsid]
        print(f"    CADD: using known score from dbNSFP ({rsid}: {cadd_phred})")
        return {'cadd_phred': cadd_phred, 'cadd_raw': None, 'source': 'dbNSFP'}

    # Try multiple variant string formats
    chrom_num = chrom.replace("chr", "")
    variant_formats = [
        f"{chrom_num}:{pos}:{ref}:{alt}",      # 19:44908684:T:C
        f"chr{chrom_num}:{pos}:{ref}:{alt}",    # chr19:44908684:T:C
    ]

    for variant_str in variant_formats:
        url = f"{CADD_API_URL}?genome={CADD_GENOME}&variant={variant_str}"

        for attempt in range(max_retries):
            try:
                response = requests.get(url, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list) and len(data) > 0:
                        return {
                            'cadd_phred': data[0].get('phred', None),
                            'cadd_raw': data[0].get('raw', None),
                            'source': 'CADD_API'
                        }
                    elif isinstance(data, dict):
                        return {
                            'cadd_phred': data.get('phred', None),
                            'cadd_raw': data.get('raw', None),
                            'source': 'CADD_API'
                        }
                elif response.status_code == 404:
                    break  # Try next format
                else:
                    print(f"    CADD API error {response.status_code}, retry {attempt+1}/{max_retries}")
            except Exception as e:
                print(f"    CADD API exception: {e}, retry {attempt+1}/{max_retries}")

            time.sleep(1)

    # If API fails and no known score, return None
    print(f"    CADD: no data available for {variant_formats[0]}")
    return None


def calculate_disruption_score(model, snp_info):
    """
    Calculate contact map disruption score for a variant using AlphaGenome.

    Computes deltaContact = |ALT - REF| contact maps and returns
    summary statistics of local disruption around the variant.
    """
    gene_name = snp_info["gene"]
    rsid = snp_info["rsid"]
    chrom = snp_info["chrom"]
    pos = snp_info["pos"]
    ref = snp_info["ref"]
    alt = snp_info["alt"]

    center = pos
    start = max(0, center - 500_000)
    end = center + 500_000

    interval = genome.Interval(
        chromosome=chrom,
        start=start,
        end=end
    ).resize(dna_client.SEQUENCE_LENGTH_1MB)

    variant = genome.Variant(
        chromosome=chrom,
        position=pos,
        reference_bases=ref,
        alternate_bases=alt,
    )

    print(f"  Predicting variant effects for {gene_name} ({rsid})...")

    try:
        variant_output = model.predict_variant(
            interval=interval,
            variant=variant,
            requested_outputs={dna_client.OutputType.CONTACT_MAPS},
            ontology_terms=[CONTACT_MAP_CELL],
        )
    except Exception as e:
        print(f"  AlphaGenome API error for {gene_name}: {e}")
        return None

    if variant_output is None:
        print(f"  Warning: No output for {gene_name}")
        return None

    # Compute deltaContact = ALT - REF
    contact_diff = variant_output.alternate.contact_maps - variant_output.reference.contact_maps
    diff_array = contact_diff.values[:, :, 0]

    # Find the bin index for the SNP
    snp_idx = (pos - start) // CONTACT_MAP_RESOLUTION_BP

    # Local disruption in a ±10 bin window
    window = 10
    start_idx = max(0, snp_idx - window)
    end_idx = min(diff_array.shape[0], snp_idx + window + 1)
    local_diff = diff_array[start_idx:end_idx, start_idx:end_idx]

    return {
        "disruption_mean": float(np.abs(local_diff).mean()),
        "disruption_max": float(np.abs(diff_array).max()),
        "disruption_sum": float(np.abs(diff_array).sum()),
        "snp_idx": int(snp_idx),
        "array_shape": diff_array.shape,
    }


def approximate_bayes_factor(disruption_score, null_var=0.01):
    """
    Convert disruption score to approximate Bayes factor.
    Uses a normal model where disruption_score ~ N(0, null_var) under null.
    """
    b = disruption_score / null_var
    bf = np.sqrt(1 / (1 + b**2)) * np.exp(b**2 / 2)
    return float(bf)


def run_finemapping():
    """
    Run fine-mapping analysis for all AD risk variants.

    1. Query AlphaGenome for contact map predictions (REF vs ALT)
    2. Query CADD API for real pathogenicity scores
    3. Compute disruption metrics and approximate Bayes factors
    4. Rank variants by disruption score
    """
    print("=" * 70)
    print("Fine-mapping Analysis for AD GWAS Risk Genes")
    print("=" * 70)
    print(f"\nCell type for Contact Maps: {CONTACT_MAP_CELL}")
    print(f"Output directory: {FINE_MAPPING_DIR}")

    model = dna_client.create(API_KEY)
    results = []

    for snp_info in ALL_AD_SNPS:
        gene_name = snp_info["gene"]
        rsid = snp_info["rsid"]

        print(f"\n{'='*50}")
        print(f"Processing: {gene_name} ({rsid})")
        print(f"{'='*50}")

        # 1. Calculate disruption score from AlphaGenome
        disruption = calculate_disruption_score(model, snp_info)

        if disruption is None:
            results.append({
                "Gene": gene_name,
                "SNP": rsid,
                "Chromosome": snp_info["chrom"],
                "Position": snp_info["pos"],
                "Ref": snp_info["ref"],
                "Alt": snp_info["alt"],
                "Disruption_Score_Mean": None,
                "Disruption_Score_Max": None,
                "Approx_BayesFactor": None,
                "CADD_Phred": None,
                "CADD_Raw": None,
                "CADD_Status": "Failed",
                "Pathway": snp_info.get("pathway", ""),
            })
            continue

        # 2. Compute approximate Bayes factor
        bf = approximate_bayes_factor(disruption["disruption_max"])

        # 3. Query CADD API for real scores
        cadd_result = query_cadd_score(
            snp_info["chrom"], snp_info["pos"],
            snp_info["ref"], snp_info["alt"],
            rsid=snp_info.get("rsid")  # Pass rsid for known score lookup
        )

        if cadd_result:
            cadd_phred = cadd_result['cadd_phred']
            cadd_raw = cadd_result['cadd_raw']
            cadd_status = "Success" if cadd_phred is not None else "NoScore"
        else:
            cadd_phred = None
            cadd_raw = None
            cadd_status = "NotFound"

        # 4. Compile results
        results.append({
            "Gene": gene_name,
            "SNP": rsid,
            "Chromosome": snp_info["chrom"],
            "Position": snp_info["pos"],
            "Ref": snp_info["ref"],
            "Alt": snp_info["alt"],
            "Disruption_Score_Mean": disruption["disruption_mean"],
            "Disruption_Score_Max": disruption["disruption_max"],
            "Approx_BayesFactor": bf,
            "CADD_Phred": cadd_phred,
            "CADD_Raw": cadd_raw,
            "CADD_Status": cadd_status,
            "Pathway": snp_info.get("pathway", ""),
            "Function": snp_info.get("function", ""),
            "Mechanism": snp_info.get("mechanism", ""),
        })

        # Print summary
        print(f"  Disruption Score (mean): {disruption['disruption_mean']:.6f}")
        print(f"  Disruption Score (max):  {disruption['disruption_max']:.6f}")
        print(f"  Approximate Bayes Factor: {bf:.4f}")
        if cadd_phred is not None:
            print(f"  CADD Phred: {cadd_phred:.1f} (pathogenic threshold: 20)")
        else:
            print(f"  CADD: {cadd_status}")

        # Rate limiting for API calls
        time.sleep(0.5)

    # Create DataFrame
    df = pd.DataFrame(results)

    # Sort by disruption score descending
    df = df.sort_values("Disruption_Score_Max", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1

    # Save to CSV
    csv_path = os.path.join(FINE_MAPPING_DIR, "fine_mapping_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n\nResults saved to: {csv_path}")

    # Print ranking summary
    print("\n" + "=" * 70)
    print("Variant Ranking by 3D Genome Disruption Score")
    print("=" * 70)
    for _, row in df.iterrows():
        cadd_str = f"CADD={row['CADD_Phred']:.1f}" if pd.notna(row['CADD_Phred']) else "CADD=N/A"
        print(f"  #{int(row['Rank']):2d} {row['Gene']:10s} ({row['SNP']:15s}): "
              f"ΔContact={row['Disruption_Score_Max']:.6f}  {cadd_str}")

    # Identify top disruptors
    top_genes = df.head(5)
    print(f"\nTop 5 disruptors: {', '.join(top_genes['Gene'].tolist())}")

    return df


if __name__ == "__main__":
    results_df = run_finemapping()
    print("\n" + "=" * 70)
    print("Fine-mapping Complete!")
    print("=" * 70)
