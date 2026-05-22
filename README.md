# Structure-Based Drug Design — Virtual Screening Pipeline
### AutoDock Vina | COX-2 Target | ROC/AUC Evaluation
*BIO-4371 · Summer Semester 2025*

---

## Overview

A complete, automated **Structure-Based Drug Design (SBDD)** pipeline for virtual screening, implemented in Python using **AutoDock Vina**. The pipeline targets **COX-2 (Cyclooxygenase-2)** using its crystal structure (PDB ID: `1cx2`) and evaluates screening performance with ROC/AUC and enrichment factor metrics.

The pipeline is designed to be **target-agnostic** — the binding site is detected automatically from the crystal ligand in any PDB file, making it straightforward to adapt to a new protein target.

---

## Pipeline Overview

```
Input PDB  ──▶  Protein Preparation  ──▶  Binding Site Detection (auto)
     │                                              │
Input SDF  ──▶  Ligand/Decoy Preparation  ──▶  AutoDock Vina Docking
                                                   │
                              ┌────────────────────┘
                              ▼
                     Performance Analysis
                     ├── ROC / AUC curve
                     ├── Enrichment Factor (EF @ 1%, 5%, 10%, 20%)
                     ├── RMSD pose prediction quality
                     └── Hit rate analysis
```

---

## Project Objectives

- Automatically detect the binding site from crystal ligand coordinates in the input PDB
- Prepare the protein receptor (water/ion removal, PDB → PDBQT via Open Babel)
- Batch-convert ligand and decoy compound libraries (SDF → PDBQT)
- Run high-throughput virtual screening in parallel using AutoDock Vina
- Evaluate screening performance via ROC curve, AUC, and enrichment factors
- Assess pose prediction quality via RMSD against the crystal pose

---

## Target: COX-2 (Cyclooxygenase-2)

| Property | Value |
|---|---|
| PDB ID | `1cx2` |
| Active ligands | 40 |
| Decoy molecules | 1,200 |
| Active/Decoy ratio | 1:30 |
| Total screened | 1,240 molecules |

### Screening Results

| Metric | Value |
|---|---|
| ROC AUC | 0.538 |
| PR AUC | 0.037 |
| EF @ 1% | 2.58 |
| EF @ 5% | 0.50 |
| EF @ 10% | 0.50 |
| EF @ 20% | 0.75 |
| Best docking score | −8.46 kcal/mol |

**ROC Curve:**

![ROC and PR curves](results/1cx2_roc_curves.png)

---

## Repository Structure

```
SBDD-Virtual-Screening/
├── Project.py                  # Main pipeline script (SBDDPipeline class)
├── Prepare_receptor_only.py    # Standalone receptor preparation
├── crystal_ligand.pdb          # Crystal ligand for RMSD reference
├── requirements.txt
├── .gitignore
├── 1cx2-cox2/                  # Input data
│   ├── 1cx2.pdb                # Protein structure
│   ├── cox2-ligands.sdf        # Active compounds (40)
│   └── cox2-decoys.sdf         # Decoy molecules (1,200)
└── results/                    # Pre-computed results for COX-2
    ├── 1cx2_roc_curves.png
    ├── 1cx2_docking_results.csv
    └── 1cx2_summary_report.txt
```

---

## Requirements

### System Tools

| Tool | Install |
|---|---|
| AutoDock Vina | `conda install -c bioconda autodock-vina` |
| Open Babel | `conda install -c conda-forge openbabel` |

### Python Libraries

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install pandas numpy matplotlib scikit-learn
conda install -c conda-forge rdkit   # optional — enables RMSD calculation
```

### Python Version
Python 3.8+

---

## Usage

### Basic Run (full pipeline)

```bash
python Project.py \
  --pdb 1cx2-cox2/1cx2.pdb \
  --ligands 1cx2-cox2/cox2-ligands.sdf \
  --decoys 1cx2-cox2/cox2-decoys.sdf
```

### Skip re-preparation (re-use existing PDBQT files)

```bash
python Project.py \
  --pdb 1cx2-cox2/1cx2.pdb \
  --ligands 1cx2-cox2/cox2-ligands.sdf \
  --decoys 1cx2-cox2/cox2-decoys.sdf \
  --skip-prep
```

### Receptor Preparation Only

```bash
python Prepare_receptor_only.py --pdb 1cx2-cox2/1cx2.pdb
```

### Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--pdb` | Input protein PDB file | required |
| `--ligands` | Active ligands SDF | required |
| `--decoys` | Decoy molecules SDF | required |
| `--work-dir` | Working directory | `./sbdd_work` |
| `--skip-prep` | Skip ligand/receptor preparation | False |
| `--workers` | Parallel CPU workers | auto (≤6) |

---

## Implementation Details

### Binding Site Detection (Automatic)
The script reads `HETATM` records from the input PDB, excludes common buffer molecules (HOH, SO4, PO4, ions), and computes the centroid of the remaining crystal ligand atoms. The search box size is computed from the ligand's spatial extent: `size = clamp(2 × max_dist + 8, 15, 25)` Å.

### Parallel Docking
Molecules are processed in chunks of 50 using Python's `ProcessPoolExecutor`. Each Vina subprocess is assigned 1 CPU core, enabling CPU-count-based scaling. Docking parameters are set for fast screening:
- `exhaustiveness = 1`
- `num_modes = 1`
- `energy_range = 0.5`
- `timeout = 60 s` per molecule

### Screening Evaluation
- **ROC/AUC**: Actives labeled `1`, decoys labeled `0`; scores are negated docking energies (lower energy → higher rank → higher score)
- **Enrichment Factor**: `EF(x%) = (actives_in_top_x%) / (total_actives × x%)`
- **RMSD**: Computed with RDKit `rdMolAlign` against `crystal_ligand.pdb` (requires RDKit)

---

## Key Design Decisions

- **Open Babel instead of Meeko** for format conversion — better control over crystal ligand extraction and simpler cross-platform compatibility
- **Separate `Prepare_receptor_only.py`** — isolates receptor prep so it can be rerun independently without re-docking
- **Auto binding site** — pipeline works on any PDB target without manual coordinate input
- **Chunk-based parallel processing** — prevents process pool exhaustion for large compound libraries

---

## Related Projects

- [KNIME-PROJECTS](https://github.com/shayanfoka/Knime-Projects) — QSPR Modeling with XGBoost (Chemoinformatics)
- [streamlit_project_sh](https://github.com/shayanfoka/streamlit_project_sh) — Interactive ML & Data Analysis Dashboard

---

## Author

**Shayan Hatami** · Master's in Medical Informatics  
[GitHub](https://github.com/shayanfoka)
