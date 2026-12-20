"""SMILES -> species. Species are identified by standard InChI, so resonance forms such as N#C[S-] and [N-]=C=S
or different SMILES of the same molecule map to the same parameters. Whether a SMILES is a neutral molecule or an
ionic liquid is decided with MoleculeResolver (structure types 'neutral' and 'ionic_liquid'). An input that is not a
valid SMILES is taken as a compound name and resolved to a SMILES with MoleculeResolver (requires internet access)."""
import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


_RESOLVER = None


def structure_type(smiles):
    """Structure type of a SMILES from MoleculeResolver.get_structure_type_from_SMILES: 'neutral', 'ionic_liquid'
    (a neutral salt whose cations all consist of carbon and non-metals only; the anions are not checked), 'salt'
    (any other neutral salt, e.g. with a metal cation), 'ion', 'mixture_ions', 'mixture_neutrals', ... or None if
    a fragment cannot be parsed. The resolver is created on first use (the import takes a few seconds)."""
    return _resolver().get_structure_type_from_SMILES(smiles)


def _resolver():
    global _RESOLVER
    if _RESOLVER is None:
        from moleculeresolver import MoleculeResolver
        _RESOLVER = MoleculeResolver()
    return _RESOLVER


def is_smiles(text):
    """True if `text` can be read as a SMILES (without sanitization). Text with spaces is always taken as a name."""
    text = text.strip()
    return bool(text) and not any(c.isspace() for c in text) and Chem.MolFromSmiles(text, sanitize=False) is not None


@lru_cache(maxsize=None)
def resolve_name(name):
    """SMILES for a compound name, looked up with MoleculeResolver in public databases and name parsers (PubChem,
    OPSIN, CIR, ...; requires internet access). The name of an ionic liquid gives its ions as 'cation.anion'."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # e.g. services that need an API key
            with _resolver() as mr:
                m = mr.find_single_molecule_crosschecked([name], ['name'])
    except Exception as e:
        raise ValueError(f'{name!r} is not a valid SMILES, and resolving it as a name failed ({e})') from e
    if m is None or not m.SMILES:
        raise ValueError(f'{name!r} is neither a valid SMILES nor a name that MoleculeResolver could resolve')
    return m.SMILES


def to_smiles(text):
    """`text` itself if it is a SMILES, otherwise the SMILES resolved from it as a name."""
    text = text.strip()
    return text if is_smiles(text) else resolve_name(text)


def _mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        m = Chem.MolFromSmiles(smiles, sanitize=False)
        if m is None:
            raise ValueError(f'cannot parse SMILES {smiles!r}')
        m.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(m)
    return m


@lru_cache(maxsize=None)
def _ion_alias():
    """InChI of an ion -> InChI of the equivalent ion it was merged into for fitting (resonance forms that InChI
    keeps apart, e.g. [N-]=C=S -> N#C[S-]; stereoisomers, e.g. (S)-lactate -> lactate)"""
    f = resources.files('openmosced.data').joinpath('ion_alias.json')
    return json.loads(f.read_text(encoding='utf-8')) if f.is_file() else {}


def _key(m, smiles):
    try:
        k = Chem.MolToInchi(m)
        if k:
            return k
    except Exception:
        pass
    return 'SMI:' + smiles


@dataclass
class Species:
    input: str
    mol: object
    key: str
    smiles: str
    charge: int
    nC: int = 0
    mol_typing: object = None     # molecule used for group typing (deuterium replaced by H)


@dataclass
class IonicLiquid:
    input: str
    key: str
    parts: list = field(default_factory=list)   # [(Species, stoichiometric count)]

    @property
    def signature(self):
        """identity of the IL: its ions (InChI) and their counts"""
        return frozenset((sp.key, n) for sp, n in self.parts)


def parse(smiles):
    """Species (neutral molecule) or IonicLiquid (ions as dot-separated SMILES), decided by MoleculeResolver.
    A name instead of a SMILES is resolved first (see resolve_name)."""
    smiles = to_smiles(smiles)
    st = structure_type(smiles)
    if st is None:
        raise ValueError(f'cannot parse SMILES {smiles!r}')
    if st == 'neutral':
        m = _mol(smiles)
        can = Chem.MolToSmiles(m)
        mt = Chem.MolFromSmiles(can.replace('[2H]', '[H]')) or m
        return Species(smiles, m, _key(m, smiles), can, 0, sum(a.GetSymbol() == 'C' for a in m.GetAtoms()), mt)
    if st == 'ionic_liquid':
        ions, cnt = {}, Counter()
        for f in smiles.split('.'):
            sp = _ion(f)
            ions[sp.key] = sp
            cnt[sp.key] += 1
        return IonicLiquid(smiles, _key(_mol(smiles), smiles), [(ions[k], n) for k, n in cnt.items()])
    if st == 'salt':
        raise ValueError(f'{smiles!r} is a salt with an inorganic cation, not an ionic liquid; the models describe ionic '
                         'liquids with organic cations (carbon and non-metals only)')
    if st in ('ion', 'mixture_ions', 'mixture_neutrals_ions'):
        raise ValueError(f'{smiles!r} is charged overall; give an ionic liquid as a neutral salt of dot-separated '
                         'cation and anion SMILES (repeat an ion for 1:2 salts)')
    raise ValueError(f'{smiles!r} is a mixture ({st}); give a single neutral molecule or a single ionic liquid')


def _ion(smiles):
    m = _mol(smiles)
    q = Chem.GetFormalCharge(m)
    if q == 0:
        raise ValueError(f'fragment {smiles!r} of an ionic liquid is not charged')
    k = _key(m, smiles)
    return Species(smiles, m, _ion_alias().get(k, k), Chem.MolToSmiles(m), q)
