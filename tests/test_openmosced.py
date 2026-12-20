import json
from pathlib import Path
import numpy as np
import pytest

import openmosced as om
from openmosced.models import load, MODELS, NotCovered
from openmosced.species import parse, _ion

REF = json.load(open(Path(__file__).parent / 'reference_rows.json', encoding='utf-8'))
EMIM_NTF2 = 'CCn1cc[n+](C)c1.O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F'
BMIM_BF4 = 'CCCCn1cc[n+](C)c1.F[B-](F)(F)F'


@pytest.mark.parametrize('mode', MODELS)
def test_reproduces_training_predictions(mode):
    """the package gives the same ln gamma_inf as the fitting code for sampled training rows"""
    err = []
    for r in REF[mode]:
        lng = om.ln_gamma_inf(r['solute'], r['solvent'], r['T'], model=mode)
        err.append(abs(lng - r['lng']))
    assert max(err) < 1e-6


@pytest.mark.parametrize('mode', ['M4', 'M5', 'M6'])
def test_group_route_matches_fitted_molecules(mode):
    """typing a known molecule from its SMILES reproduces the group-contribution parameters stored for it"""
    ps = load(mode)
    keys = [k for k, e in ps.molecules.items() if (e.get('nC') or 0) > 1][::25]
    for k in keys:
        e = ps.molecules.pop(k)
        try:
            sp = parse(e['smiles'])
            p, v, how = ps.molecule(sp)
        finally:
            ps.molecules[k] = e
        assert how.startswith('groups')
        # volume is recomputed; params scale with 1/v, so compare F-sums (p*v) and q
        np.testing.assert_allclose(p[[0, 1, 3, 4]] * v, np.asarray(e['params'])[[0, 1, 3, 4]] * e['vol'], rtol=1e-9)
        np.testing.assert_allclose(p[2], e['params'][2], rtol=1e-9)


@pytest.mark.parametrize('mode', ['M2', 'M3', 'M6'])
def test_group_route_matches_fitted_ions(mode):
    # the fits typed every training ion in its canonical resonance form, as the package does for new ions
    ps = load(mode)
    for k in list(ps.ions)[::7]:
        e = ps.ions[k]
        if mode == 'M2' and e['charge'] < 0:
            continue
        ps.ions.pop(k)
        try:
            sp = _ion(e['smiles'])
            assert sp.key == k
            p, v, how = ps.ion(sp)
        finally:
            ps.ions[k] = e
        assert how.startswith('groups')
        np.testing.assert_allclose(p[[0, 1, 3, 4]] * v, np.asarray(e['params'])[[0, 1, 3, 4]] * e['vol'], rtol=1e-9)
        np.testing.assert_allclose(p[2], e['params'][2], rtol=1e-9)


def test_auto_known_il_uses_m0():
    r = om.gamma_inf('CCCCCC', BMIM_BF4, 313.15)
    assert r.model == 'M0' and r.gamma_inf > 1


def test_auto_new_ion_pair_uses_ion_model():
    # 1-butyl-3-methylimidazolium with a known anion it is never paired with in the data -> M2 (cation groups)
    m1, m0 = load('M1'), load('M0')
    for e in m1.ions.values():
        if e['charge'] == -1:
            sv = 'CCCCn1cc[n+](C)c1.' + e['smiles']
            if parse(sv).signature not in m0.salt_by_ions:
                break
    r = om.gamma_inf('CCO', sv)
    assert r.model == 'M2' and r.solvent_route.count('fitted ion') == 1


def test_auto_new_molecule_uses_group_model():
    smi = 'CCCCCC(C)OC(=O)CC'   # 2-heptyl propanoate
    assert parse(smi).key not in load('M3').molecules
    r = om.gamma_inf(smi, EMIM_NTF2, 323.15)
    assert r.model == 'M4'
    assert r.solute_route.startswith('groups')
    assert om.gamma_inf(smi, EMIM_NTF2, 323.15, model='M6').solute_route.startswith('groups')
    assert np.isfinite(r.ln_gamma_inf)


def test_auto_new_anion_uses_m3():
    # cyanate is not an ion of the training data; M3 predicts unseen anions better than M4 in cross-validation
    sv = 'CCCCn1cc[n+](C)c1.N#C[O-]'
    with pytest.raises(NotCovered):
        om.gamma_inf('CCCCCC', sv, 313.15, model='M2')
    r = om.gamma_inf('CCCCCC', sv, 313.15)
    assert r.model == 'M3'


def test_explicit_model_not_covered():
    with pytest.raises(NotCovered):
        om.gamma_inf('CCCCCC(C)OC(=O)CC', 'CCCCCC', model='M3')


def test_temperature_array():
    r = om.gamma_inf('c1ccccc1', 'O', [298.15, 323.15, 348.15])
    assert r.ln_gamma_inf.shape == (3,)


def test_resonance_forms_same_key():
    a = parse('CCCCn1cc[n+](C)c1.N#C[N-]C#N').signature
    b = parse('CCCCn1cc[n+](C)c1.N#CN=C=[N-]').signature
    assert a == b


def test_bad_input():
    with pytest.raises(ValueError):
        om.gamma_inf('CC[N+](C)(C)C', 'CCO')          # charged molecule without counter-ion
    with pytest.raises(ValueError):
        om.gamma_inf('CCO', 'CC[N+](C)(C)C.[Cl-].[Cl-]')  # not neutral
    with pytest.raises(ValueError):
        om.gamma_inf(BMIM_BF4, 'CCO')                 # IL as solute


def test_available_models_order():
    ms = om.available_models('CCCCCC', BMIM_BF4)
    assert ms[0] == 'M0' and set(ms) == set(MODELS)


def test_merged_ion_forms_share_parameters():
    """thiocyanate written N- or S-bound, and (S)- vs racemic lactate, are the same fitted ion"""
    a = parse('CCn1cc[n+](C)c1.[N-]=C=S').signature
    b = parse('CCn1cc[n+](C)c1.N#C[S-]').signature
    assert a == b
    r1 = om.gamma_inf('CCCCCC', 'CCn1cc[n+](C)c1.[N-]=C=S', 323.15)
    r2 = om.gamma_inf('CCCCCC', 'CCn1cc[n+](C)c1.N#C[S-]', 323.15)
    assert r1.model == 'M0' and abs(r1.ln_gamma_inf - r2.ln_gamma_inf) < 1e-12
    assert parse('CC[N+]1(C)CCCC1.C[C@H](O)C(=O)[O-]').signature == parse('CC[N+]1(C)CCCC1.CC(O)C(=O)[O-]').signature


def test_structure_type_decided_by_moleculeresolver():
    from openmosced.species import structure_type, IonicLiquid, Species
    assert structure_type(BMIM_BF4) == 'ionic_liquid'
    assert structure_type('CCCCCC') == 'neutral'
    assert isinstance(parse(BMIM_BF4), IonicLiquid) and isinstance(parse('CCO'), Species)
    # 1:2 salts and dications are ionic liquids as well
    assert structure_type('C[n+]1ccn(CCCC[n+]2ccn(C)c2)c1.[Br-].[Br-]') == 'ionic_liquid'


def test_inorganic_salt_and_mixtures_rejected():
    with pytest.raises(ValueError, match='inorganic'):
        om.gamma_inf('CCO', '[Na+].[Cl-]')
    with pytest.raises(ValueError, match='mixture'):
        om.gamma_inf('CCO', 'CCCCCC.O')
    with pytest.raises(ValueError, match='mixture'):
        om.gamma_inf('CCO', BMIM_BF4 + '.CCO')
    with pytest.raises(ValueError, match='cannot parse'):
        om.gamma_inf('c1cccc1', 'CCO')                # SMILES syntax, but cannot be kekulized


def test_smiles_or_name_detection():
    from openmosced.species import is_smiles
    for s in ['CCO', 'O', 'c1ccccc1', 'CCCCn1cc[n+](C)c1.F[B-](F)(F)F', 'ClC(Cl)Cl']:
        assert is_smiles(s), s
    for s in ['ethanol', 'water', 'DMSO', 'acetic acid', '1-butyl-3-methylimidazolium tetrafluoroborate', '']:
        assert not is_smiles(s), s


def test_unresolvable_name(monkeypatch):
    import openmosced.species as sp
    def fail(name):
        raise ValueError(f'{name!r} is neither a valid SMILES nor a name that MoleculeResolver could resolve')
    monkeypatch.setattr(sp, 'resolve_name', fail)
    with pytest.raises(ValueError, match='neither a valid SMILES'):
        om.gamma_inf('not a compound', 'CCO')


def test_names_resolved_to_smiles(monkeypatch):
    # offline: replace the web lookup by a fixed table
    import openmosced.species as sp
    table = {'ethanol': 'CCO', 'water': 'O'}
    monkeypatch.setattr(sp, 'resolve_name', lambda name: table[name])
    by_name = om.gamma_inf('ethanol', 'water', T=298.15)
    by_smiles = om.gamma_inf('CCO', 'O', T=298.15)
    assert by_name.ln_gamma_inf == pytest.approx(by_smiles.ln_gamma_inf)
    assert by_name.model == by_smiles.model
    assert (by_name.solute_smiles, by_name.solvent_smiles) == ('CCO', 'O')


@pytest.mark.network
def test_name_lookup_with_moleculeresolver():
    from openmosced.species import resolve_name
    try:
        smi = resolve_name('ethanol')
    except ValueError as e:
        pytest.skip(f'name services not reachable: {e}')
    assert parse(smi).key == parse('CCO').key


@pytest.mark.parametrize('a, b', [
    ('CCCCCCCCCn1cc[n+](C)c1.F[B-](F)(F)F', 'CCCCCCCCC[n+]1ccn(C)c1.F[B-](F)(F)F'),   # new cation, charge on either N
    ('CCCCn1cc[n+](C)c1.N#C[O-]', 'CCCCn1cc[n+](C)c1.[N-]=C=O'),                    # new anion (cyanate)
])
@pytest.mark.parametrize('mode', ['M3', 'M4'])
def test_new_ion_independent_of_resonance_form(a, b, mode):
    ra, rb = om.gamma_inf('CCCCCC', a, 313.15, mode), om.gamma_inf('CCCCCC', b, 313.15, mode)
    assert ra.ln_gamma_inf == pytest.approx(rb.ln_gamma_inf, abs=1e-10)
