# openMOSCED

openMOSCED is a predictive open-source group-contribution model for limiting activity coefficients (γ∞) of neutral
molecules, both in molecular solvents and in ionic liquids (ILs). The input is SMILES or compound names. ILs are built from
their ions, and molecules or ions without data can be predicted by group contribution.

```
pip install openMOSCED
```

```python
from openmosced import gamma_inf

# ethanol in water (neutral molecules)
print(gamma_inf('CCO', 'O', T=298.15).gamma_inf)

# hexane in the ionic liquid [C4mim][BF4]
r = gamma_inf('CCCCCC', 'CCCCn1cc[n+](C)c1.F[B-](F)(F)F', T=313.15)
print(r.gamma_inf, r.model)          # most accurate applicable model is chosen automatically
print(r.solute_route, r.solvent_route)

# a specific model, several temperatures
gamma_inf('CCO', 'O', T=[298.15, 323.15], model='M6').ln_gamma_inf

# compound names instead of SMILES (resolved with MoleculeResolver, needs internet access)
r = gamma_inf('ethanol', 'water', T=298.15)
print(r.gamma_inf, r.solute_smiles, r.solvent_smiles)
gamma_inf('toluene', '1-butyl-3-methylimidazolium tetrafluoroborate', T=313.15)
```

Command line:

```
openmosced "CCCCCC(C)OC(=O)CC" "CCn1cc[n+](C)c1.O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F" -T 323.15 -v
openmosced CCO O --all          # every model that applies
openmosced ethanol water -v     # names are resolved to SMILES
```

## Input

- **Solute:** a neutral molecule as SMILES or name. ILs can only be solvents, because MOSCED-IL describes the solvent side
  of an IL only.
- **Solvent:** a neutral molecule, or an IL as dot-separated ions (`cation.anion`, repeat an ion for 1:2 salts) or by
  its name.
- **Names:** an input that is not a valid SMILES (or contains a space) is taken as a compound name and resolved with
  MoleculeResolver (`find_single_molecule_crosschecked`), which queries public databases and name parsers such as
  PubChem, OPSIN and CIR. This needs internet access; the SMILES used are returned as `r.solute_smiles` and
  `r.solvent_smiles` (and shown by `openmosced -v`), so please check them. Full names work best, e.g.
  `1-butyl-3-methylimidazolium tetrafluoroborate`; abbreviations such as `[BMIM][BF4]` are usually not found. Short
  names that are also valid SMILES (e.g. `CO`, `Cs`) are read as SMILES.
- **How a SMILES is classified:** whether the input is a neutral molecule or an ionic liquid is decided with
  [MoleculeResolver](https://github.com/MoleculeResolver/molecule-resolver) (`get_structure_type_from_SMILES`), which splits
  the SMILES at the dots and uses the formal charges of the fragments (computed with RDKit; for SMILES input no web
  service is contacted):

  | MoleculeResolver type | Meaning | openMOSCED |
  |---|---|---|
  | `neutral` | one uncharged molecule | molecule (solute or solvent) |
  | `ionic_liquid` | neutral salt whose cations all consist of carbon and non-metals only (anions are not checked) | IL (solvent only) |
  | `salt` | any other neutral salt, e.g. with a metal cation | rejected (`ValueError`) |
  | `ion`, `mixture_ions`, `mixture_neutrals_ions` | net charge not zero | rejected |
  | `mixture_neutrals`, `mixture_neutrals_salts` | several components | rejected |
  | `None` | a fragment cannot be parsed | rejected |

  Dications and 1:2 salts are ionic liquids as well if the charges add up to zero. MoleculeResolver is imported on the
  first call (a few seconds).
- Species are identified by standard InChI. Different SMILES of the same compound, and tautomeric or resonance forms
  that InChI merges, use the same parameters. ILs are identified by their set of ions.
- **T:** temperature in K, a scalar or an array.

## Models

`model='auto'` (the default) uses the first model in the order M0 → M2 → M1 → M3 → M4 → M6 → M5 that can
describe both components; the order follows the cross-validated errors. A measured IL uses M0, a new IL of known
ions M2, an IL with a new anion M3, and a new molecule M4 (also in an IL with a new anion). The result reports the model it used (`r.model`) and how each component was described.

| Model | ILs | Molecules | Can predict |
|---|---|---|---|
| M0 | one pseudo-component per IL | fitted | only the 329 ILs in the data |
| M1 | fitted ion parameters, mixed | fitted | new pairs of known ions |
| M2 | cation groups + fitted anions | fitted | new cations with known anions |
| M3 | cation and anion groups | fitted | new cations and anions |
| M4 | as M3 | atom-type groups (nC > 1) | new molecules |
| M5 | as M3 | UNIFAC subgroups (nC > 1) | new molecules |
| M6 | as M3 | merged UNIFAC groups (nC > 1) | new molecules |

How IL parameters are mixed from ion parameters:
- λ, τ and q: by volume fraction;
- α and β: by ion fraction;
- the IL volume is the sum of the ion volumes.

Molar volumes: Bouteloup & Mathieu increments for molecules; for ions, the van der Waals volume (Zhao et al.) converted
with a line fitted to the experimental molar volumes of 1,995 ILs at 298.15 K (Paduszyński 2019), which reproduces them
within 3.7 % on average. Molecules without Bouteloup increments use a line fitted to the Bouteloup volumes instead.

Molecules with at most one carbon atom (water, methanol, chloromethanes, …) always need fitted parameters.

The parameters are the fits with the neutral data weighted four times, refined by basin hopping. The error of each
model and validation scheme is given in the accompanying paper.

## Install

```
pip install openMOSCED
```

Python 3.11 or newer (required by MoleculeResolver); the dependencies NumPy, RDKit and MoleculeResolver are installed
automatically.
For development and tests:

```
git clone https://github.com/simonmb/openMOSCED.git
cd openMOSCED
pip install -e .[test]
pytest
```

The tests check that the package reproduces the predictions of the fitting code, for every model and on sampled
training data, to 1e-6 in ln gamma. They also check that the group typing of known species reproduces their fitted group
parameters.

Parameter files: `src/openmosced/data/params_M*.json`. They contain the fitted parameters of the models, the group
definitions and the universal constants. The experimental data are not part of the package (see Data).

## Known limitations

- Ions that are resonance forms or stereoisomers of each other were merged before fitting; molecule-resolver
  decided which ions are equivalent. Thiocyanate written `N#C[S-]` or `[N-]=C=S`, and racemic or (S)-lactate,
  therefore share one set of parameters (`src/openmosced/data/ion_alias.json`). An ion that is not in the training data is built
  from groups in a canonical resonance form, so the prediction does not depend on where the charge is written: of the
  RDKit resonance structures, those with the fewest charged atoms, then the most aromatic atoms, then the
  lexicographically first canonical SMILES. The training ions were typed the same way.
- Group-contribution predictions for unseen molecules in ILs are least reliable for amines and halogenated compounds
  (cross-validated errors of 0.7 to 1.05 in ln γ∞) and, with M6, for thiophenes (0.98).
- ILs with an anion that is not in the training data are predicted with errors of about 0.7 in ln γ∞.

## Data

The experimental data set on which the parameters were fitted (95,127 limiting activity coefficients from 660
publications, with references, documented corrections and the flags of the 6,095 entries that were not used in the fits)
is not distributed with this package. It is published in the Supporting Information of the openMOSCED paper (see How to
cite). If you use the data, please cite the paper and the original publications given for each entry.
`tests/reference_rows.json` lists 300 systems per model with the predictions of the fitting code, as a regression test;
it contains no experimental values.

## How to cite

If you use openMOSCED or its data set, please cite the accompanying paper, available as a preprint on arXiv:

> S. Müller, E. I. Sanchez Medina, P. D. Ensley Solis, *openMOSCED: A Predictive Open-Source Group-Contribution Model
> for Neutral Molecules and Ionic Liquids*, arXiv:2612.34574 (2026), [arxiv.org/abs/2612.34574](https://arxiv.org/abs/2612.34574).

```bibtex
@misc{openMOSCED,
  author        = {M{\"u}ller, Simon and Sanchez Medina, Edgar Ivan and Ensley Solis, Priscilla Debanhi},
  title         = {{openMOSCED}: A Predictive Open-Source Group-Contribution Model for Neutral Molecules and Ionic Liquids},
  year          = {2026},
  eprint        = {2612.34574},
  archivePrefix = {arXiv},
  primaryClass  = {physics.chem-ph},
  url           = {https://arxiv.org/abs/2612.34574}
}
```

Please also cite the archived version of this software (Zenodo DOI to be added).

The classification of the input also relies on MoleculeResolver; please cite it as well:
S. Müller, *How to crack a SMILES: automatic crosschecked chemical structure resolution across multiple services using
MoleculeResolver*, J. Cheminformatics 17, 117 (2025), [doi:10.1186/s13321-025-01064-7](https://doi.org/10.1186/s13321-025-01064-7).

Both references are printed by `openmosced --cite` and are available as `openmosced.CITATION`.

## License

Copyright (C) 2026 Simon Müller, Edgar I. Sanchez Medina.

openMOSCED is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See `LICENSE` (GNU LGPL v3) and `COPYING` (GNU GPL v3,
on which the LGPL builds) for details.
