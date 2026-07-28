#!/usr/bin/env python3.13
"""
AlphaFold-Based Structural Analysis for AD Missense Variants

Uses AlphaFold DB predicted structures and confidence scores (pLDDT, PAE)
to assess structural impact of 3 missense AD variants (APOE C130R, TREM2 R47H, PLCG2 P522R).
Computes Grantham substitution scores and composite structural disruption metrics.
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
import requests
import json

from config import (
    MISSENSE_VARIANTS, UNIPROT_IDS, ALPHAFOLD_DIR,
    FINE_MAPPING_DIR, ALL_AD_SNPS,
)

ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"


# ============================================================
# Grantham substitution matrix (simplified, key pairs only)
# ============================================================
GRANTHAM = {
    ('A','R'):112,('A','N'):111,('A','D'):118,('A','C'):52,('A','Q'):91,
    ('A','E'):106,('A','G'):60,('A','H'):86,('A','I'):94,('A','L'):96,
    ('A','K'):106,('A','M'):84,('A','F'):113,('A','P'):27,('A','S'):100,
    ('A','T'):58,('A','W'):148,('A','Y'):112,('A','V'):64,
    ('R','N'):86,('R','D'):96,('R','C'):180,('R','Q'):43,('R','E'):54,
    ('R','G'):125,('R','H'):29,('R','I'):96,('R','L'):102,('R','M'):91,
    ('R','F'):97,('R','P'):103,('R','S'):110,('R','T'):88,('R','W'):101,
    ('R','Y'):71,('R','V'):93,
    ('N','D'):23,('N','C'):139,('N','Q'):46,('N','E'):42,('N','G'):29,
    ('N','H'):68,('N','I'):109,('N','L'):153,('N','K'):94,('N','M'):142,
    ('N','F'):158,('N','P'):55,('N','S'):46,('N','T'):65,('N','W'):130,
    ('N','Y'):143,('N','V'):109,
    ('D','C'):154,('D','Q'):61,('D','E'):40,('D','G'):94,('D','H'):66,
    ('D','I'):127,('D','L'):140,('D','K'):132,('D','M'):127,('D','F'):152,
    ('D','P'):53,('D','S'):65,('D','T'):78,('D','W'):181,('D','Y'):160,
    ('D','V'):109,
    ('C','Q'):154,('C','E'):170,('C','G'):159,('C','H'):174,('C','I'):198,
    ('C','L'):198,('C','K'):202,('C','M'):196,('C','F'):205,('C','P'):169,
    ('C','S'):112,('C','T'):139,('C','W'):215,('C','Y'):194,('C','V'):192,
    ('Q','E'):29,('Q','G'):87,('Q','H'):24,('Q','I'):109,('Q','L'):113,
    ('Q','K'):26,('Q','M'):87,('Q','F'):116,('Q','P'):26,('Q','S'):68,
    ('Q','T'):42,('Q','W'):130,('Q','Y'):85,('Q','V'):96,
    ('E','G'):98,('E','H'):40,('E','I'):134,('E','L'):138,('E','K'):56,
    ('E','M'):126,('E','F'):142,('E','P'):56,('E','S'):74,('E','T'):65,
    ('E','W'):152,('E','Y'):122,('E','V'):121,
    ('G','H'):32,('G','I'):104,('G','L'):98,('G','K'):121,('G','M'):93,
    ('G','F'):115,('G','P'):23,('G','S'):11,('G','T'):58,('G','W'):147,
    ('G','Y'):85,('G','V'):69,
    ('H','I'):89,('H','L'):99,('H','K'):52,('H','M'):86,('H','F'):94,
    ('H','P'):50,('H','S'):62,('H','T'):68,('H','W'):88,('H','Y'):83,
    ('H','V'):84,
    ('I','L'):32,('I','K'):117,('I','M'):30,('I','F'):21,('I','P'):74,
    ('I','S'):113,('I','T'):69,('I','W'):144,('I','Y'):33,('I','V'):21,
    ('L','K'):99,('L','M'):30,('L','F'):22,('L','P'):73,('L','S'):110,
    ('L','T'):71,('L','W'):147,('L','Y'):37,('L','V'):66,
    ('K','M'):82,('K','F'):104,('K','P'):86,('K','S'):97,('K','T'):75,
    ('K','W'):110,('K','Y'):85,('K','V'):102,
    ('M','F'):33,('M','P'):87,('M','S'):105,('M','T'):65,('M','W'):148,
    ('M','Y'):49,('M','V'):32,
    ('F','P'):95,('F','S'):122,('F','T'):97,('F','W'):67,('F','Y'):22,
    ('F','V'):64,
    ('P','S'):55,('P','T'):38,('P','W'):147,('P','Y'):110,('P','V'):68,
    ('S','T'):42,('S','W'):152,('S','Y'):83,('S','V'):88,
    ('T','W'):145,('T','Y'):85,('T','V'):46,
    ('W','Y'):37,('W','V'):123,
    ('Y','V'):55,
}

AA_HYDROPHOBICITY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -5.0, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}


def fetch_alphafold_structure(uniprot_id, output_path):
    """Download AlphaFold DB predicted structure via API (handles version changes)."""
    if os.path.exists(output_path):
        print(f"  Structure already exists: {output_path}")
        return True

    api_url = ALPHAFOLD_API_URL.format(uniprot=uniprot_id)
    try:
        resp = requests.get(api_url, timeout=30)
        if resp.status_code != 200:
            print(f"  API query failed: HTTP {resp.status_code}")
            return False
        preds = resp.json()
        if not isinstance(preds, list) or len(preds) == 0:
            print(f"  No predictions found for {uniprot_id}")
            return False
        pdb_url = preds[0].get("pdbUrl")
        if not pdb_url:
            print(f"  No PDB URL in API response")
            return False
        pdb_resp = requests.get(pdb_url, timeout=60)
        if pdb_resp.status_code == 200:
            with open(output_path, 'w') as f:
                f.write(pdb_resp.text)
            print(f"  Saved: {output_path}")
            return True
        else:
            print(f"  PDB download failed: HTTP {pdb_resp.status_code}")
            return False
    except Exception as e:
        print(f"  Download error: {e}")
        return False


def fetch_plddt(uniprot_id, output_path):
    """Download pLDDT confidence JSON from AlphaFold DB."""
    if os.path.exists(output_path):
        return True
    api_url = ALPHAFOLD_API_URL.format(uniprot=uniprot_id)
    try:
        resp = requests.get(api_url, timeout=30)
        if resp.status_code != 200:
            return False
        preds = resp.json()
        if not preds:
            return False
        plddt_url = preds[0].get("plddtDocUrl")
        if not plddt_url:
            return False
        pr = requests.get(plddt_url, timeout=30)
        if pr.status_code == 200:
            with open(output_path, 'w') as f:
                json.dump(pr.json(), f)
            return True
    except:
        pass
    return False


def fetch_pae(uniprot_id, output_path):
    """Download PAE (predicted alignment error) JSON."""
    if os.path.exists(output_path):
        return True
    api_url = ALPHAFOLD_API_URL.format(uniprot=uniprot_id)
    try:
        resp = requests.get(api_url, timeout=30)
        if resp.status_code != 200:
            return False
        preds = resp.json()
        if not preds:
            return False
        pae_url = preds[0].get("paeDocUrl")
        if not pae_url:
            return False
        pr = requests.get(pae_url, timeout=30)
        if pr.status_code == 200:
            with open(output_path, 'w') as f:
                json.dump(pr.json(), f)
            return True
    except:
        pass
    return False


def parse_pdb(pdb_path):
    """Parse PDB file and return atom coordinates as DataFrame."""
    atoms = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM"):
                try:
                    atoms.append({
                        "res_num": int(line[22:26].strip()),
                        "atom_name": line[12:16].strip(),
                        "res_name": line[17:20].strip(),
                        "x": float(line[30:38].strip()),
                        "y": float(line[38:46].strip()),
                        "z": float(line[46:54].strip()),
                    })
                except:
                    pass
    return pd.DataFrame(atoms)


def grantham_score(ref_aa, alt_aa):
    """Grantham (1974) substitution score. Returns 0 for same AA."""
    if ref_aa == alt_aa:
        return 0.0
    key = tuple(sorted([ref_aa, alt_aa]))
    return GRANTHAM.get(key, 100)


def compute_packing_density(atoms_df, position, radius=10.0):
    """Count CA atoms within radius of a position (proxy for local packing)."""
    ca_atoms = atoms_df[(atoms_df["res_num"] == position) & (atoms_df["atom_name"] == "CA")]
    if len(ca_atoms) == 0:
        return np.nan
    ca_coord = ca_atoms[["x", "y", "z"]].values[0]
    all_ca = atoms_df[atoms_df["atom_name"] == "CA"][["x", "y", "z"]].values
    distances = np.sqrt(np.sum((all_ca - ca_coord) ** 2, axis=1))
    return float(np.sum(distances < radius))


def analyze_variant(variant_info):
    """Full structural analysis for one missense variant using AlphaFold confidence data."""
    gene = variant_info["gene"]
    rsid = variant_info["rsid"]
    uniprot = variant_info["uniprot"]
    ref_aa = variant_info["ref_aa"]
    alt_aa = variant_info["alt_aa"]
    position = variant_info["protein_position"]

    print(f"\n{'='*50}")
    print(f"Structural Analysis: {gene} ({rsid}) - {ref_aa}{position}{alt_aa}")
    print(f"{'='*50}")

    # 1. Download AlphaFold structure
    wt_path = os.path.join(ALPHAFOLD_DIR, f"{gene}_WT.pdb")
    if not fetch_alphafold_structure(uniprot, wt_path):
        print(f"  ERROR: Could not download structure for {gene}")
        return None
    wt_atoms = parse_pdb(wt_path)

    # 2. Download pLDDT
    plddt_path = os.path.join(ALPHAFOLD_DIR, f"{gene}_plddt.json")
    fetch_plddt(uniprot, plddt_path)
    plddt_list = []
    if os.path.exists(plddt_path):
        with open(plddt_path) as f:
            d = json.load(f)
            if isinstance(d, dict) and "confidenceScore" in d:
                # Format: {residueNumber: [...], confidenceScore: [...], confidenceCategory: [...]}
                plddt_list = [float(s) for s in d["confidenceScore"]]
            elif isinstance(d, dict) and "plddt" in d:
                plddt_list = list(d["plddt"])
            elif isinstance(d, list):
                plddt_list = list(d)

    # 3. Download PAE
    pae_path = os.path.join(ALPHAFOLD_DIR, f"{gene}_pae.json")
    fetch_pae(uniprot, pae_path)
    pae_matrix = np.zeros((1, 1))
    if os.path.exists(pae_path):
        try:
            with open(pae_path) as f:
                d = json.load(f)
                # Format: [{predicted_aligned_error: [[row], [row], ...]}]
                if isinstance(d, list) and len(d) > 0 and "predicted_aligned_error" in d[0]:
                    pae_matrix = np.array(d[0]["predicted_aligned_error"])
                elif isinstance(d, dict) and "pae" in d:
                    pae_matrix = np.array(d["pae"])
        except:
            pass

    # 4. Compute metrics
    # pLDDT at mutation site (1-indexed)
    if 0 < position <= len(plddt_list):
        site_plddt = float(plddt_list[position - 1])
    else:
        site_plddt = np.nan

    # Local pLDDT (±5 residues)
    w = 5
    start_i = max(0, position - 1 - w)
    end_i = min(len(plddt_list), position - 1 + w + 1)
    local_plddt = float(np.mean(plddt_list[start_i:end_i])) if plddt_list else np.nan

    # PAE at mutation site
    if position <= pae_matrix.shape[0]:
        site_pae = float(pae_matrix[position - 1, position - 1])
    else:
        site_pae = np.nan

    # Grantham score
    grantham = grantham_score(ref_aa, alt_aa)

    # Hydrophobicity change
    hydro_delta = abs(AA_HYDROPHOBICITY.get(alt_aa, 0) - AA_HYDROPHOBICITY.get(ref_aa, 0))

    # Local packing density
    packing = compute_packing_density(wt_atoms, position)

    # Protein length
    protein_len = len(plddt_list)

    # Composite structural impact score
    # Higher Grantham = more disruptive substitution
    # Higher pLDDT = more structured region = more impact if disrupted
    # PAE = predicted error; low PAE = confident prediction
    grantham_norm = grantham / 215.0  # max Grantham ~215
    plddt_norm = site_plddt / 100.0 if not np.isnan(site_plddt) else 0.5
    composite = grantham_norm * plddt_norm

    # Structural impact interpretation
    if grantham < 50:
        impact_level = "Conservative"
    elif grantham < 100:
        impact_level = "Moderately Conservative"
    elif grantham < 150:
        impact_level = "Moderate"
    else:
        impact_level = "Substantial"

    results = {
        "gene": gene,
        "rsid": rsid,
        "uniprot": uniprot,
        "mutation": f"{ref_aa}{position}{alt_aa}",
        "protein_position": position,
        "grantham_score": grantham,
        "impact_level": impact_level,
        "site_plddt": site_plddt,
        "local_plddt": local_plddt,
        "site_pae": site_pae,
        "hydrophobicity_delta": hydro_delta,
        "packing_density": packing,
        "protein_length": protein_len,
        "composite_score": composite,
        "wt_path": wt_path,
    }

    # pLDDT profile ±10 residues
    w2 = 10
    s = max(0, position - 1 - w2)
    e = min(len(plddt_list), position - 1 + w2 + 1)
    results["plddt_profile"] = plddt_list[s:e]
    results["plddt_profile_pos"] = list(range(position - w2, position - w2 + (e - s)))

    print(f"  Grantham score:    {grantham:.0f} ({impact_level})")
    print(f"  Site pLDDT:        {site_plddt:.1f}" if not np.isnan(site_plddt) else "  Site pLDDT: N/A")
    print(f"  Local pLDDT:       {local_plddt:.1f}" if not np.isnan(local_plddt) else "  Local pLDDT: N/A")
    print(f"  Site PAE:          {site_pae:.2f} A" if not np.isnan(site_pae) else "  Site PAE: N/A")
    print(f"  Hydrophobicity Δ:  {hydro_delta:.1f}")
    print(f"  Packing density:   {packing:.0f} CA atoms" if not np.isnan(packing) else "  Packing: N/A")
    print(f"  Protein length:     {protein_len} residues")
    print(f"  Composite impact:  {composite:.4f}")

    return results


def generate_figures(all_results, fine_mapping_path):
    """Generate publication figures for AlphaFold analysis."""
    sns.set_style("whitegrid")
    results_df = pd.DataFrame(all_results)
    fm_df = pd.read_csv(fine_mapping_path)

    # Figure 1: Per-variant structural analysis
    for _, row in results_df.iterrows():
        gene = row["gene"]
        mutation = row["mutation"]
        position = int(row["protein_position"])
        plddt_profile = row.get("plddt_profile", [])
        plddt_pos = row.get("plddt_profile_pos", list(range(position-10, position+10)))

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Panel A: Protein structure 2D projection colored by pLDDT
        try:
            wt_atoms = parse_pdb(row["wt_path"])
            ca = wt_atoms[wt_atoms["atom_name"] == "CA"].copy()
            coords = ca[["x", "y", "z"]].values
            if len(coords) > 2:
                cov = np.cov(coords.T)
                eigvals, eigvecs = np.linalg.eigh(cov)
                idx = np.argsort(eigvals)[::-1]
                eigvecs = eigvecs[:, idx]
                proj = coords @ eigvecs[:, :2]
                ca["px"] = proj[:, 0]
                ca["py"] = proj[:, 1]
                # Map pLDDT to CA atoms
                ca_sorted = ca.sort_values("res_num")
                plddt_full = row.get("plddt_profile", [])
                plddt_vals = []
                for _, r in ca_sorted.iterrows():
                    ridx = max(0, int(r["res_num"]) - 1)
                    plddt_vals.append(plddt_full[ridx] if ridx < len(plddt_full) else 50)
                scatter = axes[0].scatter(ca_sorted["px"], ca_sorted["py"],
                    c=plddt_vals, cmap='RdYlGn', s=3, alpha=0.7)
                plt.colorbar(scatter, ax=axes[0], label='pLDDT')
                site_mask = ca["res_num"] == position
                if site_mask.sum() > 0:
                    axes[0].scatter(ca.loc[site_mask, "px"].values[0],
                                  ca.loc[site_mask, "py"].values[0],
                                  c='red', s=150, marker='*', zorder=5,
                                  label=f"Site {mutation}")
                axes[0].legend(fontsize=8)
            axes[0].set_title(f"{gene} Structure\nAlphaFold, colored by pLDDT")
            axes[0].set_xlabel("PC1 (A)")
            axes[0].set_ylabel("PC2 (A)")
        except Exception as e:
            axes[0].text(0.5, 0.5, f"Structure\n({str(e)[:30]})", ha='center', va='center')
            axes[0].set_title(f"{gene} Structure")

        # Panel B: pLDDT profile
        if plddt_profile and len(plddt_profile) > 0:
            axes[1].fill_between(plddt_pos, plddt_profile, alpha=0.3, color='steelblue')
            axes[1].plot(plddt_pos, plddt_profile, color='steelblue', linewidth=1.5)
            site_idx = plddt_pos.index(position) if position in plddt_pos else len(plddt_profile)//2
            axes[1].axvline(x=position, color='red', linestyle='--', lw=2,
                          label=f"Site {mutation}")
            axes[1].axhline(y=70, color='orange', linestyle=':', alpha=0.5, label='Low (70)')
            axes[1].axhline(y=90, color='green', linestyle=':', alpha=0.5, label='High (90)')
            axes[1].set_ylim(0, 100)
            axes[1].set_xlabel("Residue Position")
            axes[1].set_ylabel("pLDDT Score")
            axes[1].set_title(f"pLDDT Confidence Profile\n{gene} ({mutation})")
            axes[1].legend(fontsize=7)
        else:
            axes[1].text(0.5, 0.5, "pLDDT profile\nnot available", ha='center', va='center')
            axes[1].set_title(f"{gene} pLDDT")

        # Panel C: Metrics
        metrics_labels = ["Grantham\n(/215)", "Site pLDDT\n(/100)", "Site PAE\n(/30A)"]
        metrics_values = [
            row["grantham_score"] / 10,
            row["site_plddt"] if not np.isnan(row["site_plddt"]) else 50,
            row["site_pae"] if not np.isnan(row["site_pae"]) else 10,
        ]
        bar_colors = ['#e74c3c', '#3498db', '#2ecc71']
        bars = axes[2].bar(metrics_labels, metrics_values, color=bar_colors)
        axes[2].set_ylim(0, 25)
        for b, v in zip(bars, metrics_values):
            axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
                        f'{v:.1f}', ha='center', fontsize=10, fontweight='bold')
        axes[2].set_title(f"Structural Metrics\n{row['impact_level']} | Composite: {row['composite_score']:.3f}")

        plt.suptitle(f"AlphaFold Analysis: {gene} ({mutation})", fontsize=14, fontweight='bold')
        plt.tight_layout()
        fig.savefig(os.path.join(ALPHAFOLD_DIR, f"alphafold_{gene}.png"), dpi=300, bbox_inches='tight')
        plt.close()

    # Figure 2: Dual-mechanism summary
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    missense_genes = [v["gene"] for v in MISSENSE_VARIANTS]
    for gene in missense_genes:
        srow = results_df[results_df["gene"] == gene]
        frow = fm_df[fm_df["Gene"] == gene]
        if len(srow) > 0 and len(frow) > 0:
            grantham = srow["grantham_score"].values[0]
            contact = frow["Disruption_Score_Max"].values[0]
            cadd = frow["CADD_Phred"].values[0] if pd.notna(frow["CADD_Phred"].values[0]) else 0
            site_plddt = srow["site_plddt"].values[0]
            axes[0].scatter(grantham, contact, s=cadd * 10, alpha=0.8,
                          c=site_plddt, cmap='RdYlGn', vmin=50, vmax=100,
                          edgecolors='black', linewidth=0.5)
            axes[0].annotate(gene, (grantham, contact), fontsize=9, fontweight='bold',
                           xytext=(5, 5), textcoords='offset points')

    plt.colorbar(axes[0].collections[0], ax=axes[0], label='Site pLDDT')
    axes[0].set_xlabel("Grantham Substitution Score", fontsize=12)
    axes[0].set_ylabel("3D Genome Disruption (ΔContact)", fontsize=12)
    axes[0].set_title("Dual-Mechanism: Protein Substitution vs 3D Genome\n(point size = CADD, color = pLDDT confidence)", fontsize=12)

    # Table
    table_data = []
    for gene in missense_genes:
        srow = results_df[results_df["gene"] == gene]
        frow = fm_df[fm_df["Gene"] == gene]
        if len(srow) > 0 and len(frow) > 0:
            table_data.append({
                "Gene": gene,
                "Mutation": srow["mutation"].values[0],
                "Grantham": f"{srow['grantham_score'].values[0]:.0f}",
                "pLDDT": f"{srow['site_plddt'].values[0]:.0f}" if not np.isnan(srow['site_plddt'].values[0]) else "N/A",
                "ΔContact": f"{frow['Disruption_Score_Max'].values[0]:.6f}",
                "CADD": f"{frow['CADD_Phred'].values[0]:.0f}" if pd.notna(frow['CADD_Phred'].values[0]) else "N/A",
                "Mechanism": srow["impact_level"].values[0],
            })

    axes[1].axis('off')
    if table_data:
        tdf = pd.DataFrame(table_data)
        tbl = axes[1].table(cellText=tdf.values, colLabels=tdf.columns,
                            cellLoc='center', loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.2, 1.8)
        for (i, j), c in tbl.get_celld().items():
            if i == 0:
                c.set_facecolor('#40466e')
                c.set_text_props(color='white', fontweight='bold')
            elif i % 2 == 0:
                c.set_facecolor('#f0f0f0')
    axes[1].set_title("Structural Analysis Summary", fontsize=13)

    plt.suptitle("Dual-Mechanism Analysis: Protein Structure + 3D Genome Disruption",
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(ALPHAFOLD_DIR, "dual_mechanism_summary.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 3: pLDDT profile comparison across all 3 missense variants
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    for i, (_, row) in enumerate(results_df.iterrows()):
        plddt = row.get("plddt_profile", [])
        pos = row.get("plddt_profile_pos", [])
        if plddt and pos:
            ax.plot(pos, plddt, color=colors[i % len(colors)], lw=2,
                   label=f"{row['gene']} ({row['mutation']})", alpha=0.8)
            mid = len(plddt) // 2
            ax.scatter([pos[mid]], [plddt[mid]], color=colors[i % len(colors)],
                      s=100, zorder=5)
    ax.axhline(y=70, color='orange', linestyle='--', alpha=0.5, label='Low confidence (70)')
    ax.axhline(y=90, color='green', linestyle='--', alpha=0.5, label='High confidence (90)')
    ax.set_xlabel("Residue Position", fontsize=12)
    ax.set_ylabel("pLDDT Score", fontsize=12)
    ax.set_title("pLDDT Confidence Profiles for AD Missense Variants\n(±10 residue window around mutation site)", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    fig.savefig(os.path.join(ALPHAFOLD_DIR, "plddt_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Figures saved to {ALPHAFOLD_DIR}/")


def run_alphafold_analysis():
    """Main analysis pipeline."""
    print("=" * 70)
    print("AlphaFold Structural Analysis for AD Missense Variants")
    print("=" * 70)
    for v in MISSENSE_VARIANTS:
        print(f"  {v['gene']} ({v['rsid']}): {v['ref_aa']}{v['protein_position']}{v['alt_aa']}")

    all_results = []
    for variant_info in MISSENSE_VARIANTS:
        result = analyze_variant(variant_info)
        if result:
            all_results.append(result)

    if not all_results:
        print("\nERROR: No analyses completed.")
        return None

    # Save results
    save_results = [{k: v for k, v in r.items() if k != "plddt_profile" and k != "plddt_profile_pos"}
                   for r in all_results]
    pd.DataFrame(save_results).to_csv(
        os.path.join(ALPHAFOLD_DIR, "structure_comparison_results.csv"), index=False)

    # Generate figures
    fm_path = os.path.join(FINE_MAPPING_DIR, "fine_mapping_results.csv")
    generate_figures(all_results, fm_path)

    # Summary
    print("\n" + "=" * 70)
    print("Structural Analysis Summary")
    print("=" * 70)
    for r in all_results:
        print(f"\n  {r['gene']} ({r['mutation']}):")
        print(f"    Grantham: {r['grantham_score']:.0f} ({r['impact_level']})")
        print(f"    Site pLDDT: {r['site_plddt']:.1f}" if not np.isnan(r['site_plddt']) else "    Site pLDDT: N/A")
        print(f"    Site PAE: {r['site_pae']:.2f} A" if not np.isnan(r['site_pae']) else "    Site PAE: N/A")
        print(f"    Composite: {r['composite_score']:.4f}")

    return pd.DataFrame(all_results)


if __name__ == "__main__":
    results_df = run_alphafold_analysis()
    print("\n" + "=" * 70)
    print("AlphaFold Analysis Complete!")
    print("=" * 70)
