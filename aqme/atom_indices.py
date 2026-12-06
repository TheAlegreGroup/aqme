"""Atom identity at AQME boundaries: maps identify atoms; indices locate them.

RDKit and ASE indices are zero-based. Convert to a backend's convention only
at its API/file boundary. User atom maps must survive every geometry operation.
"""

import math
import json
import hashlib

from rdkit import Chem


def integer_index(value, name="atom index", minimum=0):
    """Reject fractional, negative and non-finite identifiers without truncation."""
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
            raise ValueError
        index = int(number)
        if index < minimum:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}: {value!r}") from exc
    return index


def atom_map_to_index(mol):
    """Return unique positive map labels and their zero-based positions."""
    result = {}
    for atom in mol.GetAtoms():
        label = atom.GetAtomMapNum()
        if label <= 0:
            continue
        if label in result:
            raise ValueError(f"Atom mapping {label} appears multiple times; each label must identify one atom")
        result[label] = atom.GetIdx()
    return result


def atom_map_text(mol):
    """Serialize map labels in the actual coordinate order, including mapped H."""
    atom_map_to_index(mol)
    return ";".join(
        f"{atom.GetAtomMapNum()}:{atom.GetIdx()}:{atom.GetSymbol()}"
        for atom in mol.GetAtoms() if atom.GetAtomMapNum() > 0
    )


def atom_order_signature(mol):
    """Fingerprint the ordered graph without its mutable map labels/coordinates."""
    data = (
        [(a.GetAtomicNum(), a.GetIsotope(), int(a.GetChiralTag())) for a in mol.GetAtoms()],
        sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType())) for b in mol.GetBonds()),
    )
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def refresh_atom_map_metadata(mol):
    """Keep auxiliary metadata consistent with the authoritative SDF atoms."""
    text = atom_map_text(mol)
    if text:
        mol.SetProp("AQME_ATOM_MAP", text)
        mol.SetProp("AQME_ATOM_ORDER", atom_order_signature(mol))
    elif mol.HasProp("AQME_ATOM_MAP"):
        mol.ClearProp("AQME_ATOM_MAP")
    groups = [
        [a.GetAtomMapNum(), a.GetIntProp("AQME_HAPTIC_GROUP"), a.GetIntProp("AQME_HAPTIC_OFFSET")]
        for a in mol.GetAtoms() if a.HasProp("AQME_HAPTIC_GROUP")
    ]
    if groups:
        mol.SetProp("AQME_HAPTIC_GROUPS", json.dumps(groups))
    return mol


def validate_geometry_order(mol, elements, coordinates):
    """Coordinates may change positions, but must not change atom identities."""
    expected = [atom.GetSymbol() for atom in mol.GetAtoms()]
    if expected != list(elements) or len(coordinates) != len(expected):
        raise ValueError("Atom ordering/count mismatch between molecular structure and XYZ geometry")


def atomic_values(values, n_atoms):
    """Read MORFEUS's one-based dictionary by key, never insertion order."""
    if set(values) != set(range(1, n_atoms + 1)):
        raise ValueError("Atomic descriptor indices do not match the XYZ atom rows")
    return [values[index] for index in range(1, n_atoms + 1)]


def write_mapped_sdf(writer, mol, *args):
    """V2000's three-character map field truncates labels >= 1000; use V3000."""
    refresh_atom_map_metadata(mol)
    if any(atom.GetAtomMapNum() > 999 for atom in mol.GetAtoms()):
        writer.SetForceV3000(True)
    writer.write(mol, *args)


def copy_atom_identity(source, target):
    """Restore maps and provenance after an order-preserving XYZ round trip."""
    validate_geometry_order(source, [a.GetSymbol() for a in target.GetAtoms()],
                            range(target.GetNumAtoms()))
    atom_map_to_index(source)
    for original, atom in zip(source.GetAtoms(), target.GetAtoms()):
        atom.SetAtomMapNum(original.GetAtomMapNum())
        if original.HasProp("AQME_HAPTIC_GROUP"):
            atom.SetIntProp("AQME_HAPTIC_GROUP", original.GetIntProp("AQME_HAPTIC_GROUP"))
            atom.SetIntProp("AQME_HAPTIC_OFFSET", original.GetIntProp("AQME_HAPTIC_OFFSET"))
    for name in source.GetPropNames(includePrivate=True):
        if name != "_Name":
            target.SetProp(name, source.GetProp(name))
    return refresh_atom_map_metadata(target)


def align_conformer_atoms(reference, mol):
    """Align a conformer to the reference graph while respecting every map label.

    Unmapped symmetry-equivalent atoms have no user-specified identity; mapped
    hydrogens, isotopes and stereochemistry constrain the correspondence.
    """
    reference_maps, maps = atom_map_to_index(reference), atom_map_to_index(mol)
    if set(reference_maps) != set(maps) or reference.GetNumAtoms() != mol.GetNumAtoms():
        raise ValueError("Conformer atom counts/map labels differ from the reference molecule")
    query = Chem.Mol(reference)
    target = Chem.Mol(mol)
    for structure in (query, target):
        for atom in structure.GetAtoms():
            atom.SetAtomMapNum(0)
    parameters = Chem.SubstructMatchParameters()
    parameters.useChirality = True
    parameters.setExtraFinalCheck(
        lambda target_mol, match: all(match[index] == maps[label] for label, index in reference_maps.items())
    )
    match = target.GetSubstructMatch(query, parameters)
    if match:
        aligned = Chem.RenumberAtoms(mol, list(match))
        # RDKit renumbers the graph/coordinates but drops molecule properties.
        # Charge, multiplicity, energy and provenance remain part of the record.
        for name in mol.GetPropNames(includePrivate=True):
            aligned.SetProp(name, mol.GetProp(name))
        return refresh_atom_map_metadata(aligned)
    raise ValueError("Conformer connectivity/stereochemistry or mapped-atom identities differ")
