"""Parameter sets M0-M6 and how each one describes a component.

M0  every IL is its own pseudo-component (fitted IL parameters)
M1  IL parameters from fitted ion parameters (ion-additive)
M2  cations from atom-type groups, anions fitted
M3  cations and anions from atom-type groups
M4  M3 + molecules (nC > 1) from atom-type groups
M5  M3 + molecules (nC > 1) from classical UNIFAC subgroups (+ atom types for leftover atoms)
M6  as M5, rare UNIFAC subgroups merged into their main group
Molecules have fitted parameters in M0-M3; in M4-M6 only molecules with at most one carbon atom keep fitted ones.
"""
import json
from functools import lru_cache
from importlib import resources
import numpy as np

from . import groups as G
from .volume import molar_volume

Q_LO, Q_HI = 0.8, 1.1
MODELS = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6']
DESCRIPTION = {
    'M0': 'IL as pseudo-component', 'M1': 'ion parameters', 'M2': 'cation groups + fitted anions',
    'M3': 'cation + anion groups', 'M4': 'M3 + molecule atom-type groups', 'M5': 'M3 + molecule UNIFAC subgroups',
    'M6': 'M3 + molecule UNIFAC groups (rare subgroups merged)'}
PNAMES = ['lam', 'tau', 'q', 'alpha', 'beta']


class NotCovered(Exception):
    """The model cannot describe this component."""


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class ParamSet:
    def __init__(self, data):
        self.mode = data['mode']
        self.u = data['universal']
        self.mix = data['mix']
        self.calibration = data['vol_calibration']
        self.ion_calibration = data.get('ion_vol_calibration', self.calibration)
        self.molecules = data['molecules']
        self.salts = data['salts']
        self.salt_by_ions = {frozenset(e['parts'].items()): e for e in self.salts.values()}
        self.ions = data['ions']
        self.cgroups = data.get('group_contributions') or {}
        self.agroups = data.get('anion_group_contributions') or {}
        self.mgroups = data.get('molecule_group_contributions') or {}

    # ------------------------------------------------------------ group contribution (Small/Fedors)
    @staticmethod
    def _gc(counts, table, vol):
        F = np.zeros(5); qr = 0.0; n = 0
        for g, c in counts.items():
            e = table[g]
            F += c * np.asarray(e['F']); qr += c * e['q_raw']; n += c
        p = np.array([F[0] / vol, F[1] / vol, Q_LO + (Q_HI - Q_LO) * _sigmoid(qr / n), F[3] / vol, F[4] / vol])
        return p

    # ------------------------------------------------------------ components
    def molecule(self, sp):
        """(params, volume, how) for a neutral molecule."""
        e = self.molecules.get(sp.key)
        if e is not None:
            return np.asarray(e['params']), e['vol'], 'fitted' if self.mode in ('M0', 'M1', 'M2', 'M3') or sp.nC <= 1 else 'groups (known molecule)'
        if self.mode not in ('M4', 'M5', 'M6'):
            raise NotCovered(f'{self.mode} has no parameters for molecule {sp.smiles} (only molecules in the training data)')
        if sp.nC <= 1:
            raise NotCovered(f'molecules with at most one carbon atom need fitted parameters ({sp.smiles} is not in the data)')
        counts, missing = G.molecule_groups(sp.mol_typing, self.mode, self.mgroups)
        if counts is None:
            raise NotCovered(f'{self.mode}: group {missing} of {sp.smiles} was never fitted')
        v = molar_volume(sp.mol, sp.smiles, False, self.calibration)
        p = self._gc(counts, self.mgroups, v)
        return p, v, 'groups ' + ' '.join(f'{k}x{n}' for k, n in sorted(counts.items()))

    def ion(self, sp):
        """(params, volume, how) of one ion."""
        cation = sp.charge > 0
        e = self.ions.get(sp.key)
        grouped = self.mode in ('M3', 'M4', 'M5', 'M6') or (self.mode == 'M2' and cation)
        if e is not None:
            return np.asarray(e['params']), e['vol'], 'groups (known ion)' if grouped else 'fitted ion'
        if not grouped:
            raise NotCovered(f'{self.mode} has no parameters for ion {sp.smiles}')
        table = self.cgroups if cation else self.agroups
        counts, missing = G.ion_groups_resonance(sp.mol, sp.charge, table)
        if counts is None:
            raise NotCovered(f'{self.mode}: ion group {missing} of {sp.smiles} was never fitted')
        v = molar_volume(sp.mol, sp.smiles, True, self.calibration, self.ion_calibration)
        p = self._gc(counts, table, v)
        return p, v, 'groups ' + ' '.join(f'{k_}x{n}' for k_, n in sorted(counts.items()))

    def salt(self, il):
        """(params, volume, how) of an ionic liquid (solvent side only)."""
        if self.mode == 'M0':
            e = self.salt_by_ions.get(il.signature)
            if e is None:
                raise NotCovered(f'M0 only knows the {len(self.salts)} ILs of the training data')
            return np.asarray(e['params']), e['vol'], 'fitted IL'
        P, V, N, how = [], [], [], []
        for sp, n in il.parts:
            p, v, h = self.ion(sp)
            P.append(p); V.append(v); N.append(n); how.append(f'{sp.smiles}: {h}')
        P, V, N = map(np.asarray, (P, V, N))
        w = {'vol': N * V / (N * V).sum(), 'mole': N / N.sum()}
        p = np.array([w[self.mix[n]] @ P[:, c] for c, n in enumerate(PNAMES)])
        return p, float((N * V).sum()), '; '.join(how)


@lru_cache(maxsize=None)
def load(mode):
    if mode not in MODELS:
        raise ValueError(f'unknown model {mode!r}; choose one of {MODELS} or "auto"')
    with resources.files('openmosced.data').joinpath(f'params_{mode}.json').open('r', encoding='utf-8') as f:
        return ParamSet(json.load(f))
