#!/usr/bin/env python3
"""
Structure-Based Drug Design Project - Complete AutoDock Vina Pipeline
BIO-4371 - Summer Semester 2025

Complete workflow:
1. Protein preparation (PDB -> PDBQT)
2. Ligand conversion (SDF -> PDBQT using Open Babel)
3. Docking with AutoDock Vina
4. Virtual screening evaluation (ROC, AUC)
5. Pose prediction quality assessment (RMSD)

Required packages:
- conda install -c bioconda autodock-vina
- conda install -c conda-forge openbabel
- pip install scikit-learn pandas numpy matplotlib
- Optional: conda install -c conda-forge rdkit

Usage: python Project.py --pdb receptor.pdb --ligands ligands.sdf --decoys decoys.sdf [options]
"""

import os
import sys
import argparse
import subprocess
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import multiprocessing
import json
import signal  

# For ROC/AUC calculation
try:
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
    import matplotlib.pyplot as plt
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: scikit-learn/matplotlib not found. Install with: pip install scikit-learn matplotlib")

# For molecular operations and RMSD calculation 
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    print("Warning: RDKit not found. Install with: conda install -c conda-forge rdkit")

class SBDDPipeline:
    def __init__(self, pdb_file: str, ligands_sdf: str, decoys_sdf: str, work_dir: str = "./sbdd_work"):
        self.pdb_file = Path(pdb_file)
        self.ligands_sdf = Path(ligands_sdf)
        self.decoys_sdf = Path(decoys_sdf)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(exist_ok=True)
        
        self.pdb_id = self.pdb_file.stem
        
        self.protein_dir = self.work_dir / "protein"
        self.ligand_dir = self.work_dir / "ligands"
        self.decoy_dir = self.work_dir / "decoys"
        self.docking_dir = self.work_dir / "docking"
        self.results_dir = self.work_dir / "results"
        
        for d in [self.protein_dir, self.ligand_dir, self.decoy_dir, self.docking_dir, self.results_dir]:
            d.mkdir(exist_ok=True)
        
        self.check_dependencies()
        self.docking_results = []

    def check_dependencies(self):
        tools = {
            'vina': shutil.which('vina'),
            'obabel': shutil.which('obabel'),
            'python': shutil.which('python')
        }
        print("Checking dependencies:")
        for tool, path in tools.items():
            status = "✓" if path else "✗"
            print(f"  {tool}: {status}")

        if not tools['vina']:
            print("\nERROR: AutoDock Vina not found. Install with: conda install -c bioconda autodock-vina")
            sys.exit(1)
        if not tools['obabel']:
            print("\nERROR: Open Babel not found. Install with: conda install -c conda-forge openbabel")
            sys.exit(1)
        if not HAS_SKLEARN:
            print("\nWarning: scikit-learn missing. ROC/AUC analysis will be limited.")
        if not HAS_RDKIT:
            print("\nWarning: RDKit missing. RMSD calculation disabled.")

    def prepare_receptor(self):
        """Prepare receptor for docking by cleaning PDB and converting to PDBQT"""
        print(f"Preparing receptor from {self.pdb_file}")
        output_file = self.protein_dir / f"{self.pdb_id}_prepared.pdbqt"
        cleaned_pdb = self.protein_dir / f"{self.pdb_id}_clean.pdb"

        # Step 1: Extract binding site from original PDB BEFORE cleaning
        binding_site = self.get_binding_site_from_crystal_structure(self.pdb_file)

        # Step 2: Clean PDB file - remove waters and ligands for docking
        try:
            with open(self.pdb_file, 'r') as f_in, open(cleaned_pdb, 'w') as f_out:
                for line in f_in:
                    if line.startswith(('ATOM', 'TER')):
                        # Keep protein atoms only
                        f_out.write(line)
                    # Remove ALL HETATM records for clean receptor
        except Exception as e:
            print(f"Error cleaning PDB file: {e}")
            return None

        # Step 3: Convert cleaned PDB to PDBQT using Open Babel
        cmd = [
            'obabel',
            str(cleaned_pdb),
            '-O', str(output_file),
            '-xh',    # Add hydrogens
            '-xr',    # Remove water
            '-xc',    # Add charges
            '-p 7.4'  # pH for protonation
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Error converting to PDBQT: {result.stderr}")
                return None
        
            if not output_file.exists():
                print("PDBQT file was not created")
                return None
            
            print(f"Receptor prepared successfully: {output_file}")
            print(f"Extracted binding site: center=({binding_site['center_x']:.1f}, {binding_site['center_y']:.1f}, {binding_site['center_z']:.1f}), size={binding_site['size']} Å")
            return output_file, binding_site  # Return both receptor and binding site

        except Exception as e:
            print(f"Error in receptor preparation: {e}")
            return None
    
    def prepare_ligands(self, sdf_file: Path, output_dir_name: str, label: str):
        print(f"Preparing {label} from {sdf_file}")
        output_dir = self.work_dir / output_dir_name
        output_dir.mkdir(exist_ok=True)

        # Split SDF into individual molecules using Open Babel
        temp_dir = output_dir / "temp_sdf"
        temp_dir.mkdir(exist_ok=True)
        cmd_split = [
            'obabel', str(sdf_file),
            '-O', str(temp_dir / f"{label}_.sdf"),
            '-m'
        ]
        result = subprocess.run(cmd_split, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Failed to split {label} SDF file: {result.stderr}")
            return []

        sdf_files = list(temp_dir.glob("*.sdf"))
        pdbqt_files = []

        for i, mol_sdf in enumerate(sdf_files):
            mol_name = f"{label}_{i:04d}"
            pdbqt_file = output_dir / f"{mol_name}.pdbqt"
            cmd_convert = [
                'obabel', str(mol_sdf),
                '-O', str(pdbqt_file),
                '--gen3d',
                '-h'
            ]
            result = subprocess.run(cmd_convert, capture_output=True, text=True)
            if result.returncode == 0:
                pdbqt_files.append((pdbqt_file, mol_name))
            else:
                print(f"Failed to convert {mol_sdf}: {result.stderr}")

        shutil.rmtree(temp_dir)
        print(f"Prepared {len(pdbqt_files)} {label} molecules.")
        return pdbqt_files

    def get_binding_site_from_crystal_structure(self, receptor_pdb: Path):
        """Extract binding site coordinates from crystal ligands in the receptor PDB file"""
        print("Extracting binding site from crystal ligands in receptor structure...")
        ligand_coords = []
        ligand_residues_found = []
        
        with open(receptor_pdb, 'r') as f:
            for line in f:
                if line.startswith('HETATM'):
                    residue = line[17:20].strip()
                    if residue not in ['HOH', 'WAT', 'SO4', 'PO4', 'CL', 'NA', 'MG', 'CA', 'ZN']:
                        ligand_residues_found.append(residue)
                        try:
                            x = float(line[30:38])
                            y = float(line[38:46])
                            z = float(line[46:54])
                            ligand_coords.append([x, y, z])
                        except ValueError:
                            continue
        
        print(f"DEBUG: Found crystal ligand residues: {set(ligand_residues_found)}")
        print(f"DEBUG: Found {len(ligand_coords)} crystal ligand atoms")
        
        if ligand_coords:
            coords = np.array(ligand_coords)
            center = np.mean(coords, axis=0)
            max_dist = np.max(np.linalg.norm(coords - center, axis=1))
            size = max(15, min(25, int(max_dist * 2 + 8)))  # Limit size to reasonable range
            binding_site = {
                'center_x': float(center[0]),
                'center_y': float(center[1]),
                'center_z': float(center[2]),
                'size': size
            }
            print(f"Binding site center: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}), size: {size} Å")
            return binding_site
        else:
            print("WARNING: No crystal ligands found, using default binding site - this will be slow!")
            return {'center_x': 0.0, 'center_y': 0.0, 'center_z': 0.0, 'size': 20}

    def dock_molecule(self, receptor_file: Path, ligand_file: Path, binding_site: dict, output_file: Path):
        """Dock a single molecule with parameters optimized for speed"""
        cmd = [
            'vina',
            '--receptor', str(receptor_file),
            '--ligand', str(ligand_file),
            '--out', str(output_file),
            '--center_x', str(binding_site['center_x']),
            '--center_y', str(binding_site['center_y']),
            '--center_z', str(binding_site['center_z']),
            '--size_x', str(min(binding_site['size'], 20)),  # Cap at 20 Å
            '--size_y', str(min(binding_site['size'], 20)),
            '--size_z', str(min(binding_site['size'], 20)),
            '--exhaustiveness', '1',     # Minimum exhaustiveness for fastest possible runtime
            '--num_modes', '1',         # Only keep best pose
            '--energy_range', '0.5',    # Smaller energy range for speed
            '--seed', '42',             # Fixed seed for reproducibility and speed
            '--cpu', '1'                # Single CPU per process for better parallelization
        ]
        
        try:
            # Set environment variables and create new process group
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(os.environ, OMP_NUM_THREADS='1'),
                start_new_session=True  
            )
            
            try:
                stdout, stderr = process.communicate(timeout=60)  # Reduce to 1 minute timeout
                if process.returncode == 0:
                    return self._parse_vina_energy(output_file)
                else:
                    print(f"Docking failed for {ligand_file.name}: {stderr}")
                    return None
            except subprocess.TimeoutExpired:
                print(f"Docking timed out for {ligand_file.name} (>60s)")
                try:
                    # Kill the process group
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                except:
                    pass
                return None
                
        except Exception as e:
            print(f"Error docking {ligand_file.name}: {e}")
            return None

    def _parse_vina_energy(self, output_file: Path):
        """Parse Vina energy from output PDBQT file"""
        try:
            with open(output_file, 'r') as f:
                for line in f:
                    if 'REMARK VINA RESULT:' in line:
                        parts = line.split()
                        try:
                            energy = float(parts[3])  # The energy is the 4th element
                            return energy
                        except (IndexError, ValueError):
                            continue
            print(f"Warning: No energy found in {output_file}")
            return 0.0
        except Exception as e:
            print(f"Error reading {output_file}: {e}")
            return 0.0

    def run_virtual_screening(self, receptor_file: Path, binding_site: dict, max_workers: int = None, skip_prep: bool = False):
        print("Starting virtual screening...")
        
        if skip_prep:
            # Use existing prepared files
            ligand_files = [(Path(f), f.stem) for f in self.ligand_dir.glob("*.pdbqt")]
            decoy_files = [(Path(f), f.stem) for f in self.decoy_dir.glob("*.pdbqt")]
            print(f"Using existing prepared files:\nLigands: {len(ligand_files)}\nDecoys: {len(decoy_files)}")
        else:
            ligand_files = self.prepare_ligands(self.ligands_sdf, "ligands", "ligand")
            decoy_files = self.prepare_ligands(self.decoys_sdf, "decoys", "decoy")

        all_molecules = []
        for f, name in ligand_files:
            all_molecules.append((f, name, 1))
        for f, name in decoy_files:
            all_molecules.append((f, name, 0))

        if max_workers is None:
            max_workers = min(multiprocessing.cpu_count(), 6)  
        print(f"Using {max_workers} parallel workers")

        vs_output_dir = self.docking_dir / "virtual_screening"
        vs_output_dir.mkdir(exist_ok=True)

        results = []
        start_time = time.time()
        
        # Process in smaller chunks
        chunk_size = 50  # Process 50 molecules at a time
        num_chunks = (len(all_molecules) + chunk_size - 1) // chunk_size
        
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min((chunk_idx + 1) * chunk_size, len(all_molecules))
            chunk = all_molecules[chunk_start:chunk_end]
            
            print(f"\nProcessing chunk {chunk_idx + 1}/{num_chunks} ({chunk_start}-{chunk_end})")
            
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for ligand_file, mol_name, label in chunk:
                    out_file = vs_output_dir / f"{mol_name}_docked.pdbqt"
                    future = executor.submit(self.dock_molecule, receptor_file, ligand_file, binding_site, out_file)
                    futures.append((future, mol_name, label))

                for future, mol_name, label in futures:
                    try:
                        energy = future.result()
                        if energy is not None:
                            results.append({'molecule': mol_name, 'energy': energy, 'label': label})
                    except Exception as e:
                        print(f"Error processing {mol_name}: {e}")

            elapsed = time.time() - start_time
            completed = len(results)
            print(f"Completed {completed}/{len(all_molecules)} molecules in {elapsed:.1f}s")
            print(f"Current rate: {completed/elapsed:.1f} molecules/second")

        self.docking_results = results
        df = pd.DataFrame(results)
        result_csv = self.results_dir / f"{self.pdb_id}_docking_results.csv"
        df.to_csv(result_csv, index=False)
        
        elapsed = time.time() - start_time
        print(f"\nVirtual screening completed:")
        print(f"- Total time: {elapsed:.1f}s")
        print(f"- Average rate: {len(results)/elapsed:.1f} molecules/second")
        print(f"- Results saved to: {result_csv}")
        
        return results

    def calculate_roc_auc(self, results):
        if not HAS_SKLEARN:
            print("scikit-learn not installed, skipping ROC/AUC calculation.")
            return None

        results_sorted = sorted(results, key=lambda x: x['energy'])
        y_true = [r['label'] for r in results_sorted]
        y_scores = [-r['energy'] for r in results_sorted]

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = average_precision_score(y_true, y_scores)

        print(f"ROC AUC: {roc_auc:.3f}")
        print(f"PR AUC: {pr_auc:.3f}")

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})', color='darkorange')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")

        plt.subplot(1, 2, 2)
        plt.plot(recall, precision, label=f'PR curve (AUC = {pr_auc:.3f})', color='darkorange')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower right")

        plt.tight_layout()
        plot_file = self.results_dir / f"{self.pdb_id}_roc_curves.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ROC curves saved to: {plot_file}")

        return {'roc_auc': roc_auc, 'pr_auc': pr_auc, 'fpr': fpr, 'tpr': tpr}

    def analyze_enrichment(self, results, top_percentages=[1,5,10,20]):
        results_sorted = sorted(results, key=lambda x: x['energy'])
        total_actives = sum(r['label']==1 for r in results)
        total = len(results)

        print("\nEnrichment Analysis:")
        print(f"Total molecules: {total}")
        print(f"Total actives: {total_actives}")
        print(f"Random hit rate: {total_actives/total:.3f}")

        enrichment = {}
        for pct in top_percentages:
            top_n = int(total * pct / 100)
            top_mols = results_sorted[:top_n]
            actives_found = sum(r['label']==1 for r in top_mols)
            hit_rate = actives_found / top_n if top_n > 0 else 0
            ef = hit_rate / (total_actives/total)
            enrichment[f"top_{pct}%"] = {'hit_rate': hit_rate, 'enrichment_factor': ef, 'actives_found': actives_found}
            print(f"Top {pct}%: {actives_found}/{top_n} actives, EF={ef:.2f}")

        return enrichment

    def generate_summary_report(self, results, roc_results, enrichment_results):
        report_file = self.results_dir / f"{self.pdb_id}_summary_report.txt"
        with open(report_file, 'w') as f:
            f.write(f"Structure-Based Drug Design - Virtual Screening Report\n")
            f.write(f"{'='*60}\n\n")
            f.write(f"Target: {self.pdb_id}\n")
            f.write(f"Receptor: {self.pdb_file}\n")
            f.write(f"Ligands: {self.ligands_sdf}\n")
            f.write(f"Decoys: {self.decoys_sdf}\n")
            f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            total = len(results)
            total_actives = sum(r['label'] == 1 for r in results)
            total_decoys = total - total_actives
            f.write(f"Dataset Statistics:\n")
            f.write(f"  Total molecules: {total}\n")
            f.write(f"  Active ligands: {total_actives}\n")
            f.write(f"  Decoys: {total_decoys}\n")
            f.write(f"  Active/Decoy ratio: 1:{total_decoys/total_actives:.1f}\n\n")

            if roc_results:
                f.write(f"Performance Metrics:\n")
                f.write(f"  ROC AUC: {roc_results['roc_auc']:.3f}\n")
                f.write(f"  PR AUC: {roc_results['pr_auc']:.3f}\n\n")

            if enrichment_results:
                f.write(f"Enrichment Analysis:\n")
                for k, v in enrichment_results.items():
                    f.write(f"  {k}: EF={v['enrichment_factor']:.2f}, Hit Rate={v['hit_rate']:.3f}, Actives={v['actives_found']}\n")
                f.write("\n")

            results_sorted = sorted(results, key=lambda x: x['energy'])
            f.write("Top 10 scoring molecules:\n")
            for i, r in enumerate(results_sorted[:10]):
                label = "ACTIVE" if r['label']==1 else "DECOY"
                f.write(f"  {i+1:2d}. {r['molecule']:20s} {r['energy']:8.2f} kcal/mol ({label})\n")

        print(f"Summary report saved to: {report_file}")
        return report_file

    def calculate_rmsd(self, crystal_ligand: Path, docked_ligand: Path) -> float:
        """Calculate RMSD between crystal and docked ligand poses"""
        if not HAS_RDKIT:
            print("Warning: RDKit not available for RMSD calculation")
            return None

        try:
            # Convert PDBQT to PDB for RDKit processing
            for ligand_file in [crystal_ligand, docked_ligand]:
                pdb_file = ligand_file.with_suffix('.pdb')
                cmd = ['obabel', str(ligand_file), '-O', str(pdb_file)]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"Error converting {ligand_file} to PDB: {result.stderr}")
                    return None

            # Load structures with RDKit
            crystal_mol = Chem.MolFromPDBFile(str(crystal_ligand.with_suffix('.pdb')))
            docked_mol = Chem.MolFromPDBFile(str(docked_ligand.with_suffix('.pdb')))

            if crystal_mol is None or docked_mol is None:
                print("Error loading molecules for RMSD calculation")
                return None

            # Align molecules and calculate RMSD
            rmsd = rdMolAlign.AlignMol(docked_mol, crystal_mol)
            
            # Clean up temporary PDB files
            crystal_ligand.with_suffix('.pdb').unlink()
            docked_ligand.with_suffix('.pdb').unlink()
            
            return rmsd

        except Exception as e:
            print(f"Error calculating RMSD: {e}")
            return None

    def calculate_pose_rmsd(self, crystal_ligand_pdb: Path, docked_pose_pdbqt: Path) -> float:
        """Calculate RMSD between crystal structure ligand and docked pose"""
        if not HAS_RDKIT:
            print("RDKit not available. Cannot calculate RMSD.")
            return None
            
        try:
            # Convert crystal structure PDB to MOL format
            crystal_mol = Path(self.results_dir) / "crystal_temp.mol"
            subprocess.run([
                'obabel',
                str(crystal_ligand_pdb),
                '-O', str(crystal_mol),
                '-h'  # Add hydrogens
            ], capture_output=True)

            # Convert docked PDBQT to MOL format
            docked_mol = Path(self.results_dir) / "docked_temp.mol"
            subprocess.run([
                'obabel',
                str(docked_pose_pdbqt),
                '-O', str(docked_mol),
                '-h'
            ], capture_output=True)

            # Read molecules with RDKit
            ref_mol = Chem.SDMolSupplier(str(crystal_mol))[0]
            pose_mol = Chem.SDMolSupplier(str(docked_mol))[0]

            # Align molecules and calculate RMSD
            rmsd = AllChem.GetBestRMS(ref_mol, pose_mol)

            # Cleanup temporary files
            crystal_mol.unlink()
            docked_mol.unlink()

            return rmsd

        except Exception as e:
            print(f"Error calculating RMSD: {e}")
            return None

    def assess_pose_prediction(self, crystal_ligand: Path, docked_poses_dir: Path):
        """Assess pose prediction quality by comparing to crystal structure.
        First checks rank 1, then only checks up to rank 10 if rank 1 is not acceptable."""
        print("\nAssessing pose prediction quality...")
        
        # Get all pose files and sort them
        pose_files = sorted(list(docked_poses_dir.glob("ligand_*_docked.pdbqt")))
        if not pose_files:
            print("No docked poses found.")
            return None
            
        # First check rank 1 (best energy pose)
        rank1_pose = pose_files[0]
        rank1_rmsd = self.calculate_pose_rmsd(crystal_ligand, rank1_pose)
        if rank1_rmsd is None:
            print("Failed to calculate RMSD for best energy pose")
            return None
            
        results = [{
            'rank': 1,
            'pose_file': rank1_pose.name,
            'rmsd': rank1_rmsd,
            'acceptable': rank1_rmsd <= 2.0
        }]
        
        print(f"\nBest energy pose (Rank 1): RMSD = {rank1_rmsd:.2f} Å")
        print(f"Status: {'Acceptable' if rank1_rmsd <= 2.0 else 'Not acceptable'} (threshold: 2.0 Å)")
        
        # Only check ranks 2-10 if first pose is not acceptable
        if rank1_rmsd > 2.0:
            print("\nChecking poses up to rank 10...")
            # Take only up to next 9 poses (ranks 2-10)
            other_poses = pose_files[1:10]  
            
            for rank, pose_file in enumerate(other_poses, 2):
                rmsd = self.calculate_pose_rmsd(crystal_ligand, pose_file)
                if rmsd is not None:
                    results.append({
                        'rank': rank,
                        'pose_file': pose_file.name,
                        'rmsd': rmsd,
                        'acceptable': rmsd <= 2.0
                    })
                    if rmsd <= 2.0:
                        print(f"Found acceptable pose at rank {rank} (RMSD = {rmsd:.2f} Å)")
                        break
        
        # Find best RMSD pose among checked poses
        best_rmsd_pose = min(results, key=lambda x: x['rmsd'])
        
        if best_rmsd_pose['rank'] > 1:
            print(f"\nBest RMSD pose found:")
            print(f"Rank: {best_rmsd_pose['rank']}")
            print(f"RMSD: {best_rmsd_pose['rmsd']:.2f} Å")
            print(f"File: {best_rmsd_pose['pose_file']}")
            
        return {
            'best_energy_pose': results[0],
            'best_rmsd_pose': best_rmsd_pose,
            'checked_poses': results  # Only includes rank 1 and any checked poses up to rank 10
        }

    def run(self):
        print(f"Starting pipeline for PDB: {self.pdb_file}")

        receptor_pdbqt = self.prepare_receptor()
        if receptor_pdbqt is None:
            print("Receptor preparation failed. Aborting.")
            return

        binding_site = self.get_binding_site_from_crystal_structure(self.pdb_file)

        vs_results = self.run_virtual_screening(receptor_pdbqt, binding_site)

        roc_results = None
        if HAS_SKLEARN:
            roc_results = self.calculate_roc_auc(vs_results)

        enrichment_results = self.analyze_enrichment(vs_results)

        self.generate_summary_report(vs_results, roc_results, enrichment_results)



def main():
    parser = argparse.ArgumentParser(description='Structure-based Drug Design Pipeline')
    parser.add_argument('--skip-prep', action='store_true', help='Skip preparation steps if files are ready')
    parser.add_argument('--pdb', required=True, help="Input receptor PDB file")
    parser.add_argument('--ligands', required=True, help="Ligands SDF file")
    parser.add_argument('--decoys', required=True, help="Decoys SDF file")
    parser.add_argument('--cores', type=int, default=None, help="Number of CPU cores to use (default: all available cores or 8 max)")
    parser.add_argument('--crystal-ligand', type=str, help='Path to crystal ligand PDB file for RMSD calculation')
    args = parser.parse_args()

    # Initialize pipeline with correct directories
    pipeline = SBDDPipeline(
        args.pdb,
        args.ligands,
        args.decoys
    )

    if args.skip_prep:
        # Use existing prepared files
        receptor_pdbqt = pipeline.protein_dir / f"{Path(args.pdb).stem}_prepared.pdbqt"
        
        if not receptor_pdbqt.exists():
            print(f"Error: Prepared receptor not found at {receptor_pdbqt}")
            return
            
        # Extract binding site from original PDB right before docking
        binding_site = pipeline.get_binding_site_from_crystal_structure(Path(args.pdb))
        print(f"Extracted binding site from original PDB for docking")
    else:
        result = pipeline.prepare_receptor()
        if result is None:
            print("Receptor preparation failed, exiting.")
            return
        receptor_pdbqt, binding_site = result

    print(f"Using binding site: center=({binding_site['center_x']:.1f}, {binding_site['center_y']:.1f}, {binding_site['center_z']:.1f}), size={binding_site['size']} Å")

    # Run virtual screening with specified number of cores
    results = pipeline.run_virtual_screening(receptor_pdbqt, binding_site, max_workers=args.cores, skip_prep=args.skip_prep)

    roc_results = pipeline.calculate_roc_auc(results)
    enrichment_results = pipeline.analyze_enrichment(results)
    pipeline.generate_summary_report(results, roc_results, enrichment_results)

    # Assess pose prediction if crystal ligand is provided
    if args.crystal_ligand:
        pose_results = pipeline.assess_pose_prediction(
            Path(args.crystal_ligand),
            Path(pipeline.docking_dir)
        )
        
        if pose_results:
            # Save pose prediction results to file
            results_file = Path(pipeline.results_dir) / "pose_prediction_results.json"
            with open(results_file, 'w') as f:
                json.dump(pose_results, f, indent=2)

if __name__ == "__main__":
    main()
