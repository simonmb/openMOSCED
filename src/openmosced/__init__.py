"""openMOSCED: predictive group-contribution MOSCED model for limiting activity coefficients of neutral molecules in
molecular solvents and ionic liquids, from SMILES or compound names.

    >>> from openmosced import gamma_inf
    >>> r = gamma_inf('CCCCCC', 'CCCCn1cc[n+](C)c1.F[B-](F)(F)F', T=313.15)
    >>> r.gamma_inf, r.model

A solvent given as dot-separated SMILES is an ionic liquid (cation.anion). With model='auto' the most accurate
model that can describe both components is used; the result reports which one.
"""
from dataclasses import dataclass
import numpy as np

from .core import ln_gamma_inf as _mosced
from .models import MODELS, DESCRIPTION, NotCovered, load
from .species import parse, IonicLiquid

__version__ = '1.0.2'
CITATION = ('S. Müller, E. I. Sanchez Medina, P. D. Ensley Solis, openMOSCED: A Predictive Open-Source '
            'Group-Contribution Model for Neutral Molecules and Ionic Liquids, arXiv:2612.34574 (2026), '
            'https://arxiv.org/abs/2612.34574\n\n'
            'The input is classified with MoleculeResolver; please cite it as well:\n'
            'S. Müller, How to crack a SMILES: automatic crosschecked chemical structure resolution across multiple '
            'services using MoleculeResolver, J. Cheminformatics 17, 117 (2025), '
            'https://doi.org/10.1186/s13321-025-01064-7')
# most accurate first for the systems each model can describe (cross-validation on the 2026 IDAC data):
# known IL -> M0; new IL from known ions -> M2 (cation groups; M1 if M2 cannot describe it); new anion -> M3 (more accurate
# than M4 for unseen anions: 0.575 vs 0.610 at neutral weight 4, 0.503 vs 0.631 at weight 1); new molecule -> M4, then M6
# and M5. Parameters: neutral weight 4 fits after basin hopping (results_r3c_w4: canonical resonance typing of the ions,
# ion volumes fitted to IL molar volumes).
AUTO_ORDER = ['M0', 'M2', 'M1', 'M3', 'M4', 'M6', 'M5']
__all__ = ['CITATION', 'gamma_inf', 'ln_gamma_inf', 'predict', 'available_models', 'Result', 'MODELS', 'AUTO_ORDER', 'NotCovered']


@dataclass
class Result:
    solute: str
    solvent: str
    T: object
    ln_gamma_inf: object
    model: str
    solute_route: str
    solvent_route: str
    solute_smiles: str = ''     # SMILES used (resolved from the input if a name was given)
    solvent_smiles: str = ''

    @property
    def gamma_inf(self):
        return np.exp(self.ln_gamma_inf)

    @property
    def model_description(self):
        return DESCRIPTION[self.model]


def _compute(mode, su, sv, T):
    ps = load(mode)
    if isinstance(su, IonicLiquid):
        raise ValueError('ionic liquids can only be solvents (MOSCED-IL describes the solvent side of an IL only)')
    p2, v2, r2 = ps.molecule(su)
    if isinstance(sv, IonicLiquid):
        p1, v1, r1 = ps.salt(sv)
    else:
        p1, v1, r1 = ps.molecule(sv)
    return _mosced(p2, p1, v2, v1, T, ps.u), r2, r1


def gamma_inf(solute, solvent, T=298.15, model='auto'):
    """Limiting activity coefficient of `solute` in `solvent` (SMILES, an IL as 'cation.anion', or compound names,
    which are resolved to SMILES with MoleculeResolver).
    T in K (scalar or array). model: 'auto' or one of M0..M6. Returns a Result (gamma_inf, ln_gamma_inf, model, routes).
    Raises NotCovered if the requested model (or, for 'auto', every model) cannot describe a component."""
    su, sv = parse(solute), parse(solvent)
    T = np.asarray(T, float)
    order = AUTO_ORDER if model == 'auto' else [model]
    reasons = []
    for m in order:
        try:
            lng, r2, r1 = _compute(m, su, sv, T)
        except NotCovered as e:
            reasons.append(f'{m}: {e}')
            continue
        lng = float(lng) if lng.ndim == 0 else lng
        return Result(solute, solvent, T if T.ndim else float(T), lng, m, r2, r1, su.input, sv.input)
    raise NotCovered('no model can describe this system:\n  ' + '\n  '.join(reasons))


def ln_gamma_inf(solute, solvent, T=298.15, model='auto'):
    return gamma_inf(solute, solvent, T, model).ln_gamma_inf


def available_models(solute, solvent):
    """models that can describe the system, most accurate first."""
    su, sv = parse(solute), parse(solvent)
    ok = []
    for m in AUTO_ORDER:
        try:
            _compute(m, su, sv, 298.15)
            ok.append(m)
        except NotCovered:
            pass
    return ok


def predict(systems, model='auto'):
    """systems: iterable of (solute, solvent, T). Returns a list of Result (None where no model applies)."""
    out = []
    for su, sv, T in systems:
        try:
            out.append(gamma_inf(su, sv, T, model))
        except NotCovered:
            out.append(None)
    return out
