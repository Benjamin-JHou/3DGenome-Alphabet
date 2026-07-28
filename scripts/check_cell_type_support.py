#!/usr/bin/env python3.13
"""
Phase 1: Audit AlphaGenome brain tissue Contact Map support

This script queries AlphaGenome's output metadata to determine which
ontology terms support Contact Map predictions. This is critical before
switching cell types across all analysis scripts.
"""

import os
import sys

# Add local alphagenome path
from alphagenome.models import dna_client

# ============================================================
# Configuration
# ============================================================

# For diagnostic script, use hardcoded key as fallback (users should set env var)
API_KEY = os.environ.get("ALPHAGENOME_API_KEY", "")

# Brain-relevant ontology terms to check
BRAIN_TERMS = [
    "UBERON:0000955",  # brain
    "UBERON:0001873",  # forebrain
    "UBERON:0001890",  # cerebral cortex
    "UBERON:0002293",  # frontal lobe
    "UBERON:0001869",  # temporal lobe
    "UBERON:0001891",  # hippocampus
    "UBERON:0000956",  # cerebellum
    "CL:0000540",      # neuron
    "CL:0000120",      # microglia
    "CL:0000670",      # pyramidal neuron
    "CL:0002616",      # cerebral cortex neuron
]

# Non-brain cell lines for comparison
CELL_LINE_TERMS = [
    "EFO:0002824",     # HCT116 (colorectal carcinoma)
    "EFO:0001187",     # MCF-7 (breast adenocarcinoma)
    "EFO:0002067",     # K562 (chronic myelogenous leukemia)
    "EFO:0001189",     # GM12878 (lymphoblastoid)
    "EFO:0002791",     # H1-hESC (embryonic stem cell)
]

# ============================================================
# Main Diagnostic
# ============================================================

def main():
    print("=" * 70)
    print("AlphaGenome Contact Map Support Audit")
    print("=" * 70)

    # Initialize client
    print("\nInitializing AlphaGenome client...")
    try:
        model = dna_client.create(API_KEY)
        print("Client initialized successfully!\n")
    except Exception as e:
        print(f"ERROR: Failed to initialize client: {e}")
        sys.exit(1)

    # Get organism metadata
    print("Querying output metadata for Homo sapiens...")
    try:
        metadata = model.output_metadata(dna_client.Organism.HOMO_SAPIENS)
        print(f"Metadata retrieved! Total output tracks: {len(metadata)}\n")
    except Exception as e:
        print(f"ERROR: Failed to get metadata: {e}")
        sys.exit(1)

    # Analyze Contact Maps specifically
    contact_map_tracks = [m for m in metadata if "CONTACT_MAPS" in str(m.assay_type) or "contact" in str(m.assay_type).lower()]
    print(f"Contact Map tracks found: {len(contact_map_tracks)}\n")

    # Print all unique ontology terms for Contact Maps
    print("-" * 70)
    print("All ontology terms available for Contact Maps:")
    print("-" * 70)

    available_terms = {}
    for track in contact_map_tracks:
        for term in track.ontology_term_ids:
            if term not in available_terms:
                available_terms[term] = []
            available_terms[term].append(track.assay_type)

    # Sort and print
    for term in sorted(available_terms.keys()):
        assays = available_terms[term]
        print(f"  {term}: {assays}")

    # Check brain terms
    print("\n" + "=" * 70)
    print("Brain-relevant terms check:")
    print("=" * 70)

    for term in BRAIN_TERMS:
        if term in available_terms:
            print(f"  [SUPPORTED] {term} - Contact Maps available")
        else:
            print(f"  [NOT FOUND] {term}")

    # Check cell line terms
    print("\n" + "=" * 70)
    print("Cell line terms check:")
    print("=" * 70)

    for term in CELL_LINE_TERMS:
        if term in available_terms:
            print(f"  [SUPPORTED] {term} - Contact Maps available")
        else:
            print(f"  [NOT FOUND] {term}")

    # Check all ontology types in metadata
    print("\n" + "=" * 70)
    print("All unique ontology terms in metadata (non-Contact Maps):")
    print("=" * 70)

    all_terms = set()
    for m in metadata:
        for term in m.ontology_term_ids:
            all_terms.add(term)

    for term in sorted(all_terms):
        if term not in available_terms:
            print(f"  {term}")

    # Try a simple prediction to verify API access
    print("\n" + "=" * 70)
    print("Testing API access with a simple prediction...")
    print("=" * 70)

    try:
        # Try with brain term
        if "UBERON:0000955" in available_terms:
            test_term = "UBERON:0000955"
            print(f"Testing with {test_term}...")
        else:
            test_term = "EFO:0002824"
            print(f"Brain not supported, testing with {test_term}...")

        result = model.predict_interval(
            dna_sequence=None,  # Will use reference
            interval_start=44900000,
            interval_end=45100000,
            ontology_terms=[test_term],
            output_types=["CONTACT_MAPS"],
            reference_genome="GRCh38"
        )
        print(f"Prediction successful! Output type: {type(result)}")
        print("API access verified!")

    except Exception as e:
        print(f"WARNING: Prediction test failed: {e}")
        print("API may have rate limits or require different parameters.")

    print("\n" + "=" * 70)
    print("Audit complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
