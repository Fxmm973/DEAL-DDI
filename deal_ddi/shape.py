"""Optional USRCAT descriptors for the separate three-view extension."""

import hashlib

import numpy as np


def shape_descriptors(smiles):
    """Generate descriptors and an availability mask in input order."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    values = np.zeros((len(smiles), 60), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)
    for row, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            continue
        if not 4 <= mol.GetNumHeavyAtoms() <= 70:
            continue
        try:
            h = Chem.AddHs(mol)
            if not AllChem.MMFFHasAllMoleculeParams(h):
                continue
            settings = AllChem.ETKDGv3()
            settings.randomSeed = int(hashlib.sha256(smi.encode()).hexdigest()[:7], 16) + 1
            settings.numThreads = 1
            settings.maxIterations = 40
            cid = AllChem.EmbedMolecule(h, settings)
            if cid < 0 or AllChem.MMFFOptimizeMolecule(h, confId=cid, maxIters=400) != 0:
                continue
            descriptor = np.asarray(rdMolDescriptors.GetUSRCAT(Chem.RemoveHs(h)), dtype=np.float32)
            if np.isfinite(descriptor).all():
                values[row] = descriptor
                valid[row] = True
        except (ValueError, RuntimeError, OverflowError):
            continue
    return values, valid
