"""Group typing used by the group-contribution models.

ions (M2, M3-M6): one atom type per heavy atom (element, aromatic, H count, charge, bonded to the charged atom, ring);
  cation groups have no prefix, anion groups the prefix 'a:'.
molecules, M5: atom types with an environment code (prefix 'm:').
molecules, M5/M6: classical UNIFAC subgroups assigned greedily (larger/specific first); atoms left over get the M4
  atom type with prefix 'x:'. M6 drops some single-molecule subgroups and merges rare ones into their main group.

At training time, a fine type used by fewer than three species was replaced by a coarser one. For a new species the
first of (fine, coarse, coarser) that exists in the model's group table is used, which reproduces that rule.
"""
from collections import Counter
from rdkit import Chem

def ion_atom_types(m):
    """One label per heavy atom: element, aromatic, H count, charge, bonded-to-charged-atom, ring."""
    charged = {a.GetIdx() for a in m.GetAtoms() if a.GetFormalCharge() != 0}
    out = []
    for a in m.GetAtoms():
        near = any(n.GetIdx() in charged for n in a.GetNeighbors()) and a.GetIdx() not in charged
        lab = (a.GetSymbol(), 'ar' if a.GetIsAromatic() else 'al', f'H{a.GetTotalNumHs()}',
               {1: '+', -1: '-', 0: ''}.get(a.GetFormalCharge(), str(a.GetFormalCharge())),
               'adj' if near else '', 'R' if a.IsInRing() else '')
        out.append(lab)
    return out


def ion_coarse(lab):
    # merge to (element, aromatic, charge/adjacency) when a fine type is rare
    return (lab[0], lab[1], '', lab[3], lab[4], '')


def ion_coarser(lab):
    return (lab[0], '', '', lab[3], '', '')


# ---------------------------------------------------------------- molecules: atom types (M4, and leftovers M5/M6)
def _env(a):
    s = a.GetSymbol()
    nb = [(b.GetBondTypeAsDouble(), b.GetOtherAtom(a)) for b in a.GetBonds()]

    def carbonyl(c):
        return c.GetSymbol() == 'C' and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(c).GetSymbol() == 'O'
                                            for b in c.GetBonds())
    if s == 'C':
        if any(o == 2 and n.GetSymbol() == 'O' for o, n in nb):
            return '=O'
        if any(o == 3 and n.GetSymbol() == 'N' for o, n in nb):
            return '#N'
        return 'X' if any(n.GetSymbol() != 'C' for o, n in nb) else ''
    if s == 'O':
        if any(o == 2 for o, n in nb):
            return '='
        if any(carbonyl(n) for o, n in nb):
            return 'acyl'
        return 'arC' if any(n.GetIsAromatic() for o, n in nb) else ''
    if s == 'N':
        if any(o == 3 for o, n in nb):
            return '#'
        if any(carbonyl(n) for o, n in nb):
            return 'acyl'
        return 'arC' if not a.GetIsAromatic() and any(n.GetIsAromatic() for o, n in nb) else ''
    if s == 'S':
        return '=O' if any(o == 2 and n.GetSymbol() == 'O' for o, n in nb) else ''
    return 'arC' if any(n.GetIsAromatic() for o, n in nb) else ''


def mol_fine(a):
    return (a.GetSymbol(), 'ar' if a.GetIsAromatic() else 'al', f'H{a.GetTotalNumHs()}',
            {1: '+', -1: '-', 0: ''}.get(a.GetFormalCharge(), str(a.GetFormalCharge())),
            'R' if a.IsInRing() else '', _env(a))


def mol_coarse(l):
    return (l[0], l[1], l[2], l[3], '', '')


def mol_coarser(l):
    return (l[0], '', '', l[3], '', '')


# ---------------------------------------------------------------- molecules: UNIFAC subgroups (M5, M6)
# (subgroup, SMARTS of exactly the subgroup's heavy atoms; recursive $() only constrains the environment)
SUBGROUPS = [
    # whole-molecule / ring subgroups
    ('FURFURAL', '[CX3H1](=O)c1ccco1'),
    ('DOH', '[OX2H1][CH2][CH2][OX2H1]'),
    ('DMSO', '[CH3][SX3](=O)[CH3]'),
    ('ACRY', '[CH2]=[CH1][CX2]#[NX1]'),
    ('DMF', '[CH3][NX3]([CH3])[CH1]=O'),
    ('HCON(CH2)2', '[CH2][NX3]([CH2])[CH1]=O'),
    ('NMP', '[CH3][NX3]1[CH2][CH2][CH2][CX3]1=O'),
    ('MORPH', '[CH2]1[CH2][OX2][CH2][CH2][NX3H1]1'),
    ('THIOPHENE', 'c1ccsc1'),                      # C4H(4-n)S, named by H count
    ('PYRIDINE', 'n1ccccc1'),                      # C5H(5-n)N, named by H count
    # amides
    ('CON(CH3)2', '[CX3](=O)[NX3]([CH3])[CH3]'),
    ('CON(CH3)CH2', '[CX3](=O)[NX3]([CH3])[CH2]'),
    ('CON(CH2)2', '[CX3](=O)[NX3]([CH2])[CH2]'),
    ('CONHCH3', '[CX3](=O)[NX3H1][CH3]'),
    ('CONHCH2', '[CX3](=O)[NX3H1][CH2]'),
    ('CONH2', '[CX3](=O)[NX3H2]'),
    # acids, esters, carbonyls
    ('COOH', '[CX3](=O)[OX2H1]'),
    ('HCOO', '[CX3H1](=O)[OX2H0]'),
    ('CH3COO', '[CH3][CX3](=O)[OX2H0]'),
    ('CH2COO', '[CH2][CX3](=O)[OX2H0]'),
    ('COO', '[CX3](=O)[OX2H0]'),
    ('CH3CO', '[CH3][CX3;$(C([#6])([#6])=O)]=O'),
    ('CH2CO', '[CH2][CX3;$(C([#6])([#6])=O)]=O'),
    ('CHO', '[CX3H1;$(C[#6])]=O'),
    # nitro, nitrile
    ('CH2NO2', '[CH2][NX3+](=O)[O-]'),
    ('CHNO2', '[CH1][NX3+](=O)[O-]'),
    ('ACNO2', 'c[NX3+](=O)[O-]'),
    ('CH3CN', '[CH3][CX2]#[NX1]'),
    ('CH2CN', '[CH2][CX2]#[NX1]'),
    # halogenated carbons
    ('CCl3', '[CX4H0](Cl)(Cl)Cl'),
    ('CHCl2', '[CX4H1](Cl)Cl'),
    ('CCl2', '[CX4H0](Cl)Cl'),
    ('CH2Cl', '[CX4H2]Cl'),
    ('CHCl', '[CX4H1]Cl'),
    ('CCl', '[CX4H0]Cl'),
    ('CF3', '[CX4H0](F)(F)F'),
    ('CF2', '[CX4H0](F)F'),
    ('CF', '[CX4H0]F'),
    ('Cl(C=C)', '[Cl;$(Cl[CX3]=[CX3])]'),
    ('ACCl', 'cCl'),
    ('ACF', 'cF'),
    # amines
    ('CH3NH2', '[CH3][NX3H2]'),
    ('CH2NH2', '[CH2][NX3H2]'),
    ('CHNH2', '[CH1][NX3H2]'),
    ('CH3NH', '[CH3][NX3H1]'),
    ('CH2NH', '[CH2][NX3H1]'),
    ('CHNH', '[CH1][NX3H1]'),
    ('CH3N', '[CH3][NX3H0;!$(N=*);!$(N[a])]'),
    ('CH2N', '[CH2][NX3H0;!$(N=*);!$(N[a])]'),
    # aromatic substituents
    ('ACOH', 'c[OX2H1]'),
    ('ACNH2', 'c[NX3H2]'),
    ('ACCH3', 'c[CX4H3]'),
    ('ACCH2', 'c[CX4H2]'),
    ('ACCH', 'c[CX4H1]'),
    # ethers, alcohols, sulfur
    ('THF', '[CH2;R][OX2H0;R]'),
    ('CH3O', '[CH3][OX2H0]'),
    ('CH2O', '[CH2][OX2H0]'),
    ('CHO(ether)', '[CH1][OX2H0]'),
    ('OH', '[OX2H1;$(O[CX4])]'),
    ('CH3SH', '[CH3][SX2H1]'),
    ('CH2SH', '[CH2][SX2H1]'),
    ('CH3S', '[CH3][SX2H0]'),
    ('CH2S', '[CH2][SX2H0]'),
    ('CHS', '[CH1][SX2H0]'),
    # unsaturated hydrocarbons
    ('CH#C', '[CH1]#[CX2]'),
    ('C#C', '[CX2H0]#[CX2H0]'),
    ('CH2=CH', '[CX3H2]=[CX3H1]'),
    ('CH=CH', '[CX3H1]=[CX3H1]'),
    ('CH2=C', '[CX3H2]=[CX3H0]'),
    ('CH=C', '[CX3H1]=[CX3H0]'),
    ('C=C', '[CX3H0]=[CX3H0]'),
    # halogens, silicon
    ('I', '[I]'),
    ('Br', '[Br]'),
    ('SiH3', '[SiH3]'), ('SiH2', '[SiH2]'), ('SiH', '[SiH1]'), ('Si', '[SiH0]'),
    # aromatic and paraffinic carbon
    ('ACH', '[cH1]'),
    ('AC', '[cH0]'),
    ('CH3', '[CX4H3]'),
    ('CH2', '[CX4H2]'),
    ('CH', '[CX4H1]'),
    ('C', '[CX4H0]'),
]
PATS = [(n, Chem.MolFromSmarts(s)) for n, s in SUBGROUPS]

# M6: rare subgroups merged into their UNIFAC main group, or dropped (molecule then built from smaller subgroups)
DROP = {'ACRY', 'DMSO', 'NMP', 'DOH'}
MERGE = {'C5H5N': 'PYRIDINE', 'C5H4N': 'PYRIDINE', 'C5H3N': 'PYRIDINE', 'C5H2N': 'PYRIDINE',
         'C4H4S': 'THIOPHENE', 'C4H3S': 'THIOPHENE',
         'CH3CN': 'CCN', 'CH2CN': 'CCN',
         'DMF': 'DMF', 'HCON(CH2)2': 'DMF',
         'CH2NO2': 'CNO2', 'CHNO2': 'CNO2',
         'C=C': 'CH=C', 'CCl2': 'CHCl2', 'CH3NH': 'CH2NH',
         'x:Ge': 'x:Sn|al|H0', 'x:Pb': 'x:Sn|al|H0'}


def unifac_fragment(m, drop=()):
    owner = [None] * m.GetNumAtoms()
    groups = Counter()
    for name, p in PATS:
        if name in drop:
            continue
        for match in m.GetSubstructMatches(p, uniquify=True):
            if any(owner[i] is not None for i in match):
                continue
            if name in ('THIOPHENE', 'PYRIDINE'):
                h = sum(m.GetAtomWithIdx(i).GetTotalNumHs() for i in match)
                name_ = f'C4H{h}S' if name == 'THIOPHENE' else f'C5H{h}N'
            else:
                name_ = name
            for i in match:
                owner[i] = name_
            groups[name_] += 1
    rest = [mol_fine(m.GetAtomWithIdx(i)) for i, o in enumerate(owner) if o is None]
    return groups, rest


def _label(prefix, t):
    return prefix + '|'.join(x for x in t if x)


def _pick(prefix, lab, coarse, coarser, table, merge=None):
    for t in (lab, coarse(lab), coarser(lab)):
        g = _label(prefix, t)
        g = (merge or {}).get(g, g)
        if g in table:
            return g
    return None


def ion_groups(m, charge, table):
    """group counts of an ion, or (None, missing label) if an atom type is not in the table."""
    prefix = '' if charge > 0 else 'a:'
    out = Counter()
    for lab in ion_atom_types(m):
        g = _pick(prefix, lab, ion_coarse, ion_coarser, table)
        if g is None:
            return None, _label(prefix, lab)
        out[g] += 1
    return dict(out), None


def resonance_forms(m):
    """Resonance structures of an ion (RDKit ResonanceMolSupplier, default flags: no charge on carbon, complete
    octets), restricted to
    those with the fewest charged atoms, i.e. without additional charge separation, and sorted by the number of aromatic
    atoms (most first) and then by canonical SMILES; unique by canonical SMILES."""
    forms = {}
    sup = Chem.ResonanceMolSupplier(m)
    for r in [m] + [x for x in sup if x is not None]:
        r = Chem.Mol(r)
        try:
            Chem.SanitizeMol(r)
        except Exception:
            continue
        forms.setdefault(Chem.MolToSmiles(r), r)
    if not forms:
        return [m]
    # fewest charged atoms (no additional charge separation), then most aromatic atoms, then canonical SMILES
    rank = {c: (sum(a.GetFormalCharge() != 0 for a in r.GetAtoms()), -sum(a.GetIsAromatic() for a in r.GetAtoms()))
            for c, r in forms.items()}
    k = min(v[0] for v in rank.values())
    return [forms[c] for c in sorted(forms, key=lambda c: (rank[c], c)) if rank[c][0] == k]


def ion_groups_resonance(m, charge, table):
    """Group counts of a new ion in a canonical resonance form, so that the result does not depend on where the
    charge is written: the form with the lexicographically first canonical SMILES among resonance_forms whose groups
    were all fitted. (None, missing label of the input form) if no form is covered."""
    for r in resonance_forms(m):            # sorted by canonical SMILES
        c, _ = ion_groups(r, charge, table)
        if c is not None:
            return c, None
    return ion_groups(m, charge, table)


def molecule_groups(m, mode, table):
    """group counts of a neutral molecule for M4/M5/M6, or (None, missing label)."""
    out = Counter()
    if mode == 'M4':
        for a in m.GetAtoms():
            lab = mol_fine(a)
            g = _pick('m:', lab, mol_coarse, mol_coarser, table)
            if g is None:
                return None, _label('m:', lab)
            out[g] += 1
        return dict(out), None
    drop, merge = (DROP, MERGE) if mode == 'M6' else ((), {})
    g0, rest = unifac_fragment(m, drop)
    for name, n in g0.items():
        name = merge.get(name, name)
        if name not in table:
            return None, name
        out[name] += n
    for lab in rest:
        g = _pick('x:', lab, mol_coarse, mol_coarser, table, merge)
        if g is None:
            return None, _label('x:', lab)
        out[g] += 1
    return dict(out), None
