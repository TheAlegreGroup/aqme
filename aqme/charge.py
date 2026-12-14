"""Resolve electronic states consistently at AQME module boundaries.

Multiplicity is always 2S+1 inside AQME and FAMEX. Only xTB interfaces using
unpaired-electron counts receive multiplicity minus one.
"""

import math
import re

from rdkit import Chem


def state_integer(value, name):
    """Accept integral numeric input, including CSV strings, without rounding."""
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
            raise ValueError
        result = int(number)
        if name == 'mult' and result < 1:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer" + (" >= 1" if name == 'mult' else "") + f": {value!r}") from exc
    return result


def resolve_charge_mult(charge=None, mult=None, mol=None, file_charge=None, file_mult=None):
    """Use explicit options, then record metadata, then molecular defaults."""
    if mol is not None:
        if file_charge is None and mol.HasProp('Real charge'):
            file_charge = mol.GetProp('Real charge')
        if file_mult is None and mol.HasProp('Mult'):
            file_mult = mol.GetProp('Mult')
    if charge is None:
        charge = file_charge if file_charge is not None else (Chem.GetFormalCharge(mol) if mol is not None else 0)
    if mult is None:
        mult = file_mult if file_mult is not None else (1 + sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) if mol is not None else 1)
    return state_integer(charge, 'charge'), state_integer(mult, 'mult')


def store_charge_mult(mol, charge, mult):
    """Store the effective state without changing the molecule's formal charges."""
    charge, mult = resolve_charge_mult(charge, mult)
    mol.SetProp('Real charge', str(charge))
    mol.SetProp('Mult', str(mult))
    return mol


def xyz_charge_mult(comment):
    """Read an XYZ frame's own comment: keyed fields or a plain 'charge mult'."""
    values = {}
    for key in ('charge', 'mult'):
        match = re.search(rf'\b{key}\s*=\s*([^\s,;]+)', comment, flags=re.IGNORECASE)
        if match:
            values[key] = state_integer(match.group(1), key)
    if not values and re.fullmatch(r'\s*[+-]?\d+\s+\d+\s*', comment):
        values = dict(zip(('charge', 'mult'), map(int, comment.split())))
    return resolve_charge_mult(file_charge=values.get('charge'), file_mult=values.get('mult'))


def xyz_frame_states(path):
    """Read states in frame order without borrowing metadata from another frame."""
    states = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            count = state_integer(line.strip(), 'XYZ atom count')
            if count < 1:
                raise ValueError('XYZ atom count must be positive')
            comment = next(handle, None)
            if comment is None:
                raise ValueError('XYZ frame is missing its comment')
            states.append(xyz_charge_mult(comment))
            for _ in range(count):
                if next(handle, None) is None:
                    raise ValueError('XYZ frame has fewer coordinates than its atom count')
    return states


def write_xyz_with_state(mol, path, charge=None, mult=None):
    """Keep the effective state in an XYZ comment for subsequent AQME modules."""
    charge, mult = resolve_charge_mult(charge, mult, mol)
    lines = Chem.MolToXYZBlock(mol, precision=10).splitlines()
    lines[1] = f"AQME charge={charge} mult={mult}"
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def annotate_xyz_state(path, charge, mult):
    """Update only the XYZ comment, preserving every coordinate digit."""
    charge, mult = resolve_charge_mult(charge, mult)
    with open(path, encoding='utf-8') as handle:
        lines = handle.readlines()
    lines[1] = f"AQME charge={charge} mult={mult}\n"
    with open(path, 'w', encoding='utf-8') as handle:
        handle.writelines(lines)
