"""Liquid molar volumes (cm3/mol).

Molecules: Bouteloup & Mathieu atom/ring increments. Ions: van der Waals volume from Zhao, Abraham & Zissimos (2003)
atom increments (Bondi radii for other elements), converted into a liquid volume with a line fitted to the experimental
molar volumes of ionic liquids at 298.15 K (Paduszynski 2019); the IL volume is the sum of its ion volumes. Molecules
Bouteloup cannot handle get the vdW volume calibrated against Bouteloup on the training molecules. Both sets of
coefficients are stored with the parameter set."""
import math
from collections import Counter
from rdkit import Chem

# Bouteloup increments (atom symbol + total degree - H count; ring sizes; aromatic rings)
VINC = {
    'H1-0': 0, 'Al6-3': 7.27, 'B3-0': 7.61, 'B3-1': 22.09, 'Br1-0': 27.52, 'C1-0': 14.68, 'C2-0': 9.89,
    'C2-1': 22.77, 'C3-0': -0.00, 'C3-1': 13.23, 'C3-2': 27.17, 'C4-0': -8.40, 'C4-1': 4.46, 'C4-2': 16.57,
    'C4-3': 29.58, 'Cl1-0': 24.74, 'F1-0': 17.63, 'Ge4-0': 9.36, 'Ge4-1': 25.92, 'I1-0': 35.64, 'N1-0': 14.09,
    'N2-0': 7.42, 'N2-1': 18.14, 'N3-0': -3.08, 'N3-1': 7.74, 'N3-2': 17.81, 'O1-0': 14.89, 'O2-0': 6.25,
    'O2-1': 11.78, 'P3-0': 10.42, 'P4-0': -1.94, 'P4-1': 10.06, 'Pb4-0': 14.29, 'R5': 9.41, 'R6': 6.89,
    'R<5': 10.89, 'R>6': 3.75, 'S1-0': 25.92, 'S2-0': 14.90, 'S2-1': 26.14, 'S3-0': 5.58, 'S4-0': -3.74,
    'Se2-0': 19.00, 'Si4-0': 9.28, 'Si4-1': 23.35, 'Sn4-0': 14.47, 'Ti4-0': 6.09, 'aromat': 1.82}

ZHAO = {'H': 7.24, 'C': 20.58, 'N': 15.60, 'O': 14.71, 'F': 13.31, 'Cl': 22.45, 'Br': 26.52,
        'I': 32.52, 'P': 24.43, 'S': 24.43, 'As': 26.52, 'B': 40.48, 'Si': 38.79, 'Se': 28.73, 'Te': 36.62}
_PT = Chem.GetPeriodicTable()


def bouteloup(smiles):
    """Bouteloup molar volume, or None if a fragment has no increment."""
    if smiles == 'O':
        return 18.07
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        mol.UpdatePropertyCache(strict=False)
    dic = Counter()
    for at in mol.GetAtoms():
        nD = len([x for x in at.GetNeighbors() if x.GetMass() > 2 and x.GetSymbol() == 'H'])
        dic[at.GetSymbol() + str(at.GetTotalDegree()) + '-' + str(at.GetTotalNumHs() + nD)] += 1
    for ring in mol.GetRingInfo().AtomRings():
        n = len(ring)
        dic['R>6' if n > 6 else 'R<5' if n < 5 else f'R{n}'] += 1
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            dic['aromat'] += 1
    try:
        return sum(c * VINC[k] for k, c in dic.items())
    except KeyError:
        return None


def zhao_vdw(m):
    """van der Waals volume in cm3/mol."""
    v, nH = 0.0, 0
    for a in m.GetAtoms():
        v += ZHAO.get(a.GetSymbol(), 4 / 3 * math.pi * _PT.GetRvdw(a.GetAtomicNum()) ** 3)
        nH += a.GetTotalNumHs()
    v += nH * ZHAO['H']
    nb = m.GetNumBonds() + nH
    ri = m.GetRingInfo()
    ar = sum(1 for r in ri.AtomRings() if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r))
    v = v - 5.92 * nb - 14.7 * ar - 3.8 * (ri.NumRings() - ar)
    return v * 0.6022


def molar_volume(m, canonical_smiles, is_ion, calibration, ion_calibration=None):
    """Bouteloup for neutral molecules; calibrated vdW volume for ions (ion_calibration, IL densities) and for molecules
    Bouteloup cannot handle (calibration, against Bouteloup)."""
    if not is_ion:
        v = bouteloup(canonical_smiles)
        if v:
            return v
    a, b = ion_calibration if is_ion and ion_calibration is not None else calibration
    return a * zhao_vdw(m) + b
