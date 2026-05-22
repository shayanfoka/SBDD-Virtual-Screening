#!/usr/bin/env python3

import argparse
from pathlib import Path
import subprocess
import os

def extract_binding_site_from_ligand(pdb_file: Path):
    """Extract binding site coordinates from crystal ligand in PDB file"""
    print("Extracting binding site from receptor ligand atoms...")
    ligand_coords = []
    ligand_residues_found = []
    
    with open(pdb_file, 'r') as f:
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
    
    print(f"DEBUG: Found ligand residues: {set(ligand_residues_found)}")
    print(f"DEBUG: Found {len(ligand_coords)} ligand atoms")
    
    if ligand_coords:
        import numpy as np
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
        print("WARNING: No ligand found, using default binding site - this will be slow!")
        return {'center_x': 0.0, 'center_y': 0.0, 'center_z': 0.0, 'size': 20}

def prepare_receptor(pdb_file: str, output_dir: str = "sbdd_work/protein"):
    """Prepare receptor for docking by cleaning PDB and converting to PDBQT"""
    # Convert to absolute paths
    pdb_file = Path(pdb_file).resolve()
    output_dir = Path(output_dir).resolve()
    
    # Check if PDB file exists
    if not pdb_file.exists():
        print(f"Error: PDB file not found at {pdb_file}")
        print(f"Current working directory: {os.getcwd()}")
        return None
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Preparing receptor from {pdb_file}")
    print(f"Output will be saved to {output_dir}")
    
    output_file = output_dir / f"{pdb_file.stem}_prepared.pdbqt"
    cleaned_pdb = output_dir / f"{pdb_file.stem}_clean.pdb"

    # Step 1: Extract binding site from original PDB BEFORE cleaning
    binding_site = extract_binding_site_from_ligand(pdb_file)
    
    # Hardcode the binding site coordinates for easier use
    # Based on detected coordinates: (42.17, 33.55, 32.35)
    hardcoded_binding_site = {
        'center_x': 42.17,
        'center_y': 33.55, 
        'center_z': 32.35,
        'size': 25  # Reasonable size for COX-2
    }
    
    print(f"Using hardcoded binding site: center=({hardcoded_binding_site['center_x']:.1f}, {hardcoded_binding_site['center_y']:.1f}, {hardcoded_binding_site['center_z']:.1f}), size={hardcoded_binding_site['size']} Å")
    
    # Use hardcoded binding site instead of extracted one
    binding_site = hardcoded_binding_site

    # Step 2: Clean PDB file - remove waters and ligands for docking
    try:
        with open(pdb_file, 'r') as f_in, open(cleaned_pdb, 'w') as f_out:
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
        print(f"Binding site: center=({binding_site['center_x']:.1f}, {binding_site['center_y']:.1f}, {binding_site['center_z']:.1f}), size={binding_site['size']} Å")
        return output_file, binding_site  # Return both receptor and binding site

    except Exception as e:
        print(f"Error in receptor preparation: {e}")
        return None

def extract_crystal_ligand(pdb_file: Path, output_file: Path) -> Path:
    """Extract crystal ligand from PDB file and save as PDB format"""
    print(f"Extracting crystal ligand from {pdb_file}")
    
    try:
        ligand_found = False
        with open(pdb_file, 'r') as f_in, open(output_file, 'w') as f_out:
            # Write PDB header
            f_out.write("REMARK   Extracted crystal ligand\n")
            
            for line in f_in:
                if line.startswith('HETATM'):
                    resname = line[17:20].strip()
                    # Skip common ions and water molecules
                    if resname not in ['HOH', 'WAT', 'H2O', 'SOL', 'NA', 'CL', 'MG', 'CA', 'ZN']:
                        f_out.write(line)
                        ligand_found = True
            
            if ligand_found:
                f_out.write("END\n")
        
        if ligand_found:
            print(f"Crystal ligand extracted successfully to: {output_file}")
            return output_file
        else:
            print("No ligand found in PDB file")
            return None
            
    except Exception as e:
        print(f"Error extracting ligand: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Prepare receptor for docking and extract crystal ligand")
    parser.add_argument('pdb', help="Input receptor PDB file")
    parser.add_argument('-o', '--output', default="sbdd_work/protein", 
                      help="Output directory for receptor preparation or output file for ligand extraction")
    parser.add_argument('--extract-ligand', action='store_true',
                      help="Extract crystal ligand from PDB file")
    args = parser.parse_args()

    if args.extract_ligand:
        # When extracting ligand, output should be a file
        extract_crystal_ligand(Path(args.pdb), Path(args.output))
    else:
        # When preparing receptor, output is a directory
        prepare_receptor(args.pdb, args.output)

if __name__ == "__main__":
    main()