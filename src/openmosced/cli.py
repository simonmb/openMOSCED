"""openmosced SOLUTE SOLVENT [-T 298.15 ...] [--model auto|M0..M6] [--all]; openmosced --cite"""
import argparse, sys
from . import gamma_inf, available_models, NotCovered, MODELS, CITATION


def main(argv=None):
    ap = argparse.ArgumentParser(prog='openmosced', description='Limiting activity coefficients with MOSCED '
                                 '(SMILES or compound names; ionic liquids as dot-separated cation.anion SMILES or by name).')
    ap.add_argument('solute', nargs='?'); ap.add_argument('solvent', nargs='?')
    ap.add_argument('-T', type=float, nargs='+', default=[298.15], help='temperature(s) in K')
    ap.add_argument('--model', default='auto', choices=['auto'] + MODELS)
    ap.add_argument('--all', action='store_true', help='evaluate every model that applies')
    ap.add_argument('-v', '--verbose', action='store_true', help='show how each component was described')
    ap.add_argument('--cite', action='store_true', help='print the references to cite (openMOSCED and MoleculeResolver)')
    a = ap.parse_args(argv)
    if a.cite:
        print(CITATION); return 0
    if a.solute is None or a.solvent is None:
        ap.error('SOLUTE and SOLVENT are required')
    models = available_models(a.solute, a.solvent) if a.all else [a.model]
    if not models:
        print('no model can describe this system', file=sys.stderr); return 1
    for m in models:
        try:
            r = gamma_inf(a.solute, a.solvent, a.T, m)
        except NotCovered as e:
            print(e, file=sys.stderr); return 1
        lng = [r.ln_gamma_inf] if isinstance(r.ln_gamma_inf, float) else list(r.ln_gamma_inf)
        for T, l in zip(a.T, lng):
            print(f'{r.model}  T = {T:.2f} K  ln gamma_inf = {l:.4f}  gamma_inf = {2.718281828459045 ** l:.5g}')
        if a.verbose:
            print(f'   model  : {r.model_description}')
            for lab, inp, smi, route in (('solute ', a.solute, r.solute_smiles, r.solute_route),
                                         ('solvent', a.solvent, r.solvent_smiles, r.solvent_route)):
                print(f'   {lab}: ' + (f'{inp} -> {smi}; ' if smi != inp.strip() else '') + route)
    return 0


if __name__ == '__main__':
    sys.exit(main())
