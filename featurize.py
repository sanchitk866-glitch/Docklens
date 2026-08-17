"""
featurize.py
Reproduces the exact Week 2 featurization pipeline (descriptors + Morgan
fingerprints) so a new SMILES string gets featurized identically to how
the training data was built. Feature order MUST match:
    [13 descriptors] + [2048 Morgan fingerprint bits]
because that's the column order the saved models were trained on.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

# Same 13 descriptors, same order, as week2_featurization.ipynb
DESCRIPTOR_COLS = [
    "MolWt",
    "LogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "MolarRefractivity",
    "QED",
]

# Same generator settings as week2: radius=2, fpSize=2048
_morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class InvalidSMILESError(ValueError):
    """Raised when RDKit can't parse the input SMILES."""
    pass


def validate_smiles(smiles: str) -> Chem.Mol:
    """Parse and validate a SMILES string. Raises InvalidSMILESError if invalid."""
    smiles = (smiles or "").strip()
    if not smiles:
        raise InvalidSMILESError("Please enter a SMILES string.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidSMILESError(
            f"'{smiles}' could not be parsed as a valid molecule. "
            "Check the SMILES syntax and try again."
        )
    return mol


def compute_descriptors(mol: Chem.Mol) -> dict:
    """Compute the 13 curated RDKit descriptors — same as Week 2."""
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Lipinski.NumHDonors(mol),
        "NumHAcceptors": Lipinski.NumHAcceptors(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "HeavyAtomCount": mol.GetNumHeavyAtoms(),
        "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms(mol),
        "MolarRefractivity": Descriptors.MolMR(mol),
        "QED": Descriptors.qed(mol),
    }


def compute_morgan_fingerprint(mol: Chem.Mol) -> np.ndarray:
    """Compute the 2048-bit Morgan fingerprint — same generator as Week 2."""
    fp = _morgan_generator.GetFingerprint(mol)
    return np.array(fp, dtype=float)


def featurize_smiles(smiles: str):
    """
    Full pipeline for one molecule: validate -> descriptors -> fingerprint ->
    concatenated feature vector in [descriptors, fingerprint] order.

    Returns:
        mol: RDKit Mol object (for drawing)
        desc_dict: dict of the 13 named descriptors (for display / SHAP)
        X_desc: (1, 13) array — descriptors only
        X_combined: (1, 2061) array — descriptors + fingerprint, model-ready
    """
    mol = validate_smiles(smiles)

    desc_dict = compute_descriptors(mol)
    X_desc = np.array([[desc_dict[c] for c in DESCRIPTOR_COLS]], dtype=float)

    fp = compute_morgan_fingerprint(mol)
    X_combined = np.hstack([X_desc, fp.reshape(1, -1)])

    return mol, desc_dict, X_desc, X_combined


def paffinity_to_readable(pAffinity: float) -> dict:
    """
    Convert predicted pAffinity back to a human-readable affinity.
    pAffinity = -log10(affinity_in_molar)  =>  affinity_M = 10^(-pAffinity)
    """
    affinity_M = 10 ** (-pAffinity)
    affinity_nM = affinity_M * 1e9
    affinity_uM = affinity_M * 1e6
    return {
        "pAffinity": pAffinity,
        "affinity_nM": affinity_nM,
        "affinity_uM": affinity_uM,
    }
