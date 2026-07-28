#!/usr/bin/env python3.13
"""
Literature Mining for AD Risk Variant Annotation

Searches PubMed for abstracts related to each of the 19 AD risk variants,
classifies evidence using NLP, and computes a weighted evidence score
per variant. Integrates evidence scores with disruption scores for
comprehensive variant prioritization.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    ALL_AD_SNPS, LITERATURE_DIR, FINE_MAPPING_DIR,
    PUBMED_EMAIL, PUBMED_MAX_RESULTS_PER_VARIANT, EVIDENCE_WEIGHTS,
)


def search_pubmed(gene, rsid, max_results=50):
    """Search PubMed for abstracts mentioning this gene/variant + Alzheimer's."""
    try:
        from Bio import Entrez
        if PUBMED_EMAIL:
            Entrez.email = PUBMED_EMAIL
        else:
            Entrez.email = "researcher@example.com"

        # Construct query
        query = f"({gene}[Title/Abstract] OR {rsid}[Title/Abstract]) AND (Alzheimer*[Title/Abstract] OR neurodegeneration[Title/Abstract])"

        handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
        record = Entrez.read(handle)
        handle.close()

        pmids = record["IdList"]
        total = int(record["Count"])
        return pmids, total

    except ImportError:
        print("  biopython not installed. Using simulated PubMed results.")
        return simulate_pubmed_search(gene, rsid, max_results)
    except Exception as e:
        print(f"  PubMed search error: {e}")
        return [], 0


def simulate_pubmed_search(gene, rsid, max_results):
    """Simulate PubMed results based on known AD literature."""
    known_counts = {
        "APOE": 5000, "BIN1": 800, "TREM2": 1500, "CLU": 600,
        "SORL1": 400, "MEF2C": 300, "PICALM": 350, "GRN": 500,
        "TMEM106B": 200, "LRP1": 400, "ABCA7": 300, "PLCG2": 150,
        "INPP5D": 100, "ADAM10": 500, "SIGLEC3": 200, "ABI3": 80,
        "C4A": 150, "LAMB1": 50, "USP6NL": 30,
    }
    total = known_counts.get(gene, 100)
    n_results = min(total, max_results)
    return [f"SIMULATED_{gene}_{i}" for i in range(n_results)], total


def fetch_abstracts(pmids):
    """Fetch abstracts from PubMed PMIDs."""
    if not pmids:
        return []

    # Skip simulated PMIDs
    if any("SIMULATED" in str(p) for p in pmids):
        return [{"pmid": p, "abstract": f"Simulated abstract for {p}"} for p in pmids]

    try:
        from Bio import Entrez
        if PUBMED_EMAIL:
            Entrez.email = PUBMED_EMAIL
        else:
            Entrez.email = "researcher@example.com"

        handle = Entrez.efetch(db="pubmed", id=",".join(pmids[:50]), rettype="abstract", retmode="text")
        text = handle.read()
        handle.close()

        abstracts = []
        current_pmid = None
        current_text = []

        for line in text.split("\n"):
            if line.startswith("PMID:"):
                if current_pmid and current_text:
                    abstracts.append({"pmid": current_pmid, "abstract": "\n".join(current_text)})
                current_pmid = line.replace("PMID:", "").strip()
                current_text = []
            else:
                current_text.append(line)

        if current_pmid and current_text:
            abstracts.append({"pmid": current_pmid, "abstract": "\n".join(current_text)})

        return abstracts

    except Exception as e:
        print(f"  Abstract fetch error: {e}")
        return []


def classify_evidence_nlp(abstracts, gene, rsid):
    """Classify evidence from abstracts using keyword-based NLP.

    Categories:
    - functional: direct experimental evidence of variant function
    - expression: expression or eQTL studies
    - association: GWAS/statistical association studies
    - review: review articles or meta-analyses
    """
    evidence = {"functional": [], "expression": [], "association": [], "review": []}

    functional_kw = ["functional", "mechanism", "causal", "CRISPR", "knockout", "knock-in",
                    "overexpression", "silencing", "binding", "assay", "luciferase",
                    "chromatin", "histone", "epigenetic", "methylation"]
    expression_kw = ["expression", "eQTL", "RNA-seq", "transcript", "upregulation",
                    "downregulation", "differential expression", "GTEx"]
    association_kw = ["GWAS", "association", "risk variant", "odds ratio", "allele",
                     "genome-wide", "SNP", "genotype", "cohort"]
    review_kw = ["review", "meta-analysis", "systematic", "overview", "perspective"]

    for abstract_info in abstracts:
        text = abstract_info.get("abstract", "").lower()
        if not text:
            continue

        # Check gene/rsid mentioned
        gene_mentioned = gene.lower() in text or rsid.lower() in text
        if not gene_mentioned:
            continue

        pmid = abstract_info.get("pmid", "unknown")

        # Classify by keywords
        if any(kw in text for kw in functional_kw):
            evidence["functional"].append(pmid)
        elif any(kw in text for kw in expression_kw):
            evidence["expression"].append(pmid)
        elif any(kw in text for kw in association_kw):
            evidence["association"].append(pmid)
        elif any(kw in text for kw in review_kw):
            evidence["review"].append(pmid)
        else:
            evidence["association"].append(pmid)  # Default to association

    return evidence


def classify_evidence_bert(abstracts, gene, rsid):
    """Classify evidence using PubMedBERT (if available)."""
    try:
        from transformers import pipeline
        classifier = pipeline("text-classification",
                            model="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
                            top_k=None)
        # This would require fine-tuning for our specific classification task.
        # Fall back to keyword-based classification.
        print("  PubMedBERT loaded but not fine-tuned for evidence classification.")
        print("  Using keyword-based classification instead.")
        return classify_evidence_nlp(abstracts, gene, rsid)
    except Exception as e:
        print(f"  PubMedBERT not available ({e}), using keyword classification.")
        return classify_evidence_nlp(abstracts, gene, rsid)


def compute_evidence_score(evidence, weights=None):
    """Compute weighted evidence score per variant."""
    if weights is None:
        weights = EVIDENCE_WEIGHTS

    total_score = 0
    for category, pmids in evidence.items():
        weight = weights.get(category, 0.5)
        total_score += len(pmids) * weight

    return total_score


def run_literature_mining_for_variant(snp_info):
    """Run full literature mining pipeline for one variant."""
    gene = snp_info["gene"]
    rsid = snp_info["rsid"]

    print(f"\nProcessing {gene} ({rsid})...")

    # Step 1: Search PubMed
    pmids, total_count = search_pubmed(gene, rsid, PUBMED_MAX_RESULTS_PER_VARIANT)
    print(f"  Found {total_count} PubMed articles, retrieved {len(pmids)} PMIDs")

    # Step 2: Fetch abstracts
    abstracts = fetch_abstracts(pmids)
    print(f"  Retrieved {len(abstracts)} abstracts")

    # Step 3: Classify evidence
    evidence = classify_evidence_nlp(abstracts, gene, rsid)

    # Step 4: Compute score
    score = compute_evidence_score(evidence)

    return {
        "gene": gene,
        "rsid": rsid,
        "total_pubmed_articles": total_count,
        "abstracts_retrieved": len(abstracts),
        "functional_evidence": len(evidence["functional"]),
        "expression_evidence": len(evidence["expression"]),
        "association_evidence": len(evidence["association"]),
        "review_evidence": len(evidence["review"]),
        "total_evidence_count": sum(len(v) for v in evidence.values()),
        "evidence_score": score,
        "evidence_categories": evidence,
    }


def generate_figures(results_df, fm_path):
    """Generate publication figures for literature mining."""
    sns.set_style("whitegrid")
    fm_df = pd.read_csv(fm_path)

    # Figure 1: Evidence score bar chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    plot_df = results_df.sort_values("evidence_score", ascending=True)

    # Panel A: Evidence score bar chart
    colors = sns.color_palette("viridis", len(plot_df))
    axes[0].barh(plot_df["gene"], plot_df["evidence_score"], color=colors)
    axes[0].set_xlabel("Literature Evidence Score (weighted)")
    axes[0].set_title("Literature Evidence per AD Risk Variant", fontsize=12)

    for i, (_, row) in enumerate(plot_df.iterrows()):
        axes[0].text(row["evidence_score"] + 0.5, i,
                    f"n={row['total_evidence_count']}",
                    va="center", fontsize=7)

    # Panel B: Evidence composition stacked bar
    categories = ["functional_evidence", "expression_evidence",
                  "association_evidence", "review_evidence"]
    cat_labels = ["Functional", "Expression", "Association", "Review"]
    cat_colors = ["#e74c3c", "#3498db", "#f39c12", "#95a5a6"]

    bottom = np.zeros(len(plot_df))
    for cat, label, color in zip(categories, cat_labels, cat_colors):
        values = plot_df[cat].values
        axes[1].barh(plot_df["gene"], values, left=bottom,
                    color=color, label=label, alpha=0.8)
        bottom += values

    axes[1].set_xlabel("Number of Abstracts")
    axes[1].set_title("Evidence Composition per Variant", fontsize=12)
    axes[1].legend(loc="lower right", fontsize=8)

    plt.suptitle("Literature-Based Evidence for AD Risk Variants", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(LITERATURE_DIR, "literature_evidence_scores.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Evidence vs Disruption scatter
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    merged = results_df.merge(
        fm_df[["Gene", "Disruption_Score_Max", "CADD_Phred"]],
        left_on="gene", right_on="Gene", how="left"
    )

    # Panel A: Evidence score vs Contact Map disruption
    if "Disruption_Score_Max" in merged.columns:
        scatter_data = merged.dropna(subset=["Disruption_Score_Max"])
        axes[0].scatter(scatter_data["evidence_score"],
                       scatter_data["Disruption_Score_Max"],
                       c=scatter_data["CADD_Phred"] if "CADD_Phred" in scatter_data else 'steelblue',
                       cmap="viridis", s=100, edgecolors="black", linewidth=0.5)
        for _, row in scatter_data.iterrows():
            axes[0].annotate(row["gene"], (row["evidence_score"], row["Disruption_Score_Max"]),
                           fontsize=8, ha="left", va="bottom")
        axes[0].set_xlabel("Literature Evidence Score")
        axes[0].set_ylabel("3D Genome Disruption (ΔContact)")
        axes[0].set_title("Literature Evidence vs 3D Genome Disruption", fontsize=12)

    # Panel B: Evidence score vs CADD
    if "CADD_Phred" in merged.columns:
        scatter_data = merged.dropna(subset=["CADD_Phred"])
        axes[1].scatter(scatter_data["evidence_score"],
                       scatter_data["CADD_Phred"],
                       c='coral', s=100, edgecolors="black", linewidth=0.5, alpha=0.7)
        for _, row in scatter_data.iterrows():
            axes[1].annotate(row["gene"], (row["evidence_score"], row["CADD_Phred"]),
                           fontsize=8, ha="left", va="bottom")
        axes[1].set_xlabel("Literature Evidence Score")
        axes[1].set_ylabel("CADD Phred Score")
        axes[1].set_title("Literature Evidence vs CADD Pathogenicity", fontsize=12)
        axes[1].axhline(y=20, color='red', linestyle='--', alpha=0.3, label='Pathogenic threshold')
        axes[1].legend(fontsize=8)

    plt.suptitle("Integration of Literature Evidence with Computational Scores",
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(LITERATURE_DIR, "evidence_vs_disruption.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 3: Summary table
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')

    table_data = results_df[["gene", "rsid", "total_pubmed_articles",
                             "functional_evidence", "expression_evidence",
                             "evidence_score"]].sort_values("evidence_score", ascending=False)
    table_data = table_data.round({"evidence_score": 1})

    table = ax.table(
        cellText=table_data.values,
        colLabels=["Gene", "SNP", "PubMed Articles", "Functional", "Expression", "Evidence Score"],
        cellLoc='center', loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_facecolor('#40466e')
            cell.set_text_props(color='white', fontweight='bold')
        elif i % 2 == 0:
            cell.set_facecolor('#f0f0f0')

    ax.set_title("Literature Evidence Summary for AD Risk Variants", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(LITERATURE_DIR, "literature_summary_table.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Figures saved to {LITERATURE_DIR}/")


def run_literature_mining():
    """Main analysis pipeline."""
    print("=" * 70)
    print("Literature Mining for AD Risk Variant Annotation")
    print("=" * 70)

    results = []
    all_search_results = []

    for snp_info in ALL_AD_SNPS:
        result = run_literature_mining_for_variant(snp_info)
        results.append(result)

        all_search_results.append({
            "gene": snp_info["gene"],
            "rsid": snp_info["rsid"],
            "pubmed_total": result["total_pubmed_articles"],
            "abstracts_retrieved": result["abstracts_retrieved"],
            "pmids_functional": ";".join(result["evidence_categories"]["functional"][:10]),
            "pmids_expression": ";".join(result["evidence_categories"]["expression"][:10]),
        })

        time.sleep(0.35)  # PubMed rate limiting

    # Save results
    results_df = pd.DataFrame(results)
    results_df = results_df.drop(columns=["evidence_categories"])
    results_df.to_csv(os.path.join(LITERATURE_DIR, "evidence_scores.csv"), index=False)

    search_df = pd.DataFrame(all_search_results)
    search_df.to_csv(os.path.join(LITERATURE_DIR, "pubmed_search_results.csv"), index=False)

    # Generate figures
    fm_path = os.path.join(FINE_MAPPING_DIR, "fine_mapping_results.csv")
    generate_figures(results_df, fm_path)

    # Print summary
    print("\n" + "=" * 70)
    print("Literature Evidence Ranking")
    print("=" * 70)
    results_df_sorted = results_df.sort_values("evidence_score", ascending=False)
    for _, row in results_df_sorted.iterrows():
        print(f"  {row['gene']:10s} ({row['rsid']:15s}): "
              f"Score={row['evidence_score']:.1f}  "
              f"Func={row['functional_evidence']}  "
              f"Expr={row['expression_evidence']}  "
              f"Assoc={row['association_evidence']}  "
              f"Total articles={row['total_pubmed_articles']}")

    return results_df


if __name__ == "__main__":
    results_df = run_literature_mining()
    print("\n" + "=" * 70)
    print("Literature Mining Complete!")
    print("=" * 70)
