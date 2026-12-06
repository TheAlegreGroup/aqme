"""Apply CMIN internal coordinates and frozen positions as one constraint set.

Imported only by the optional ASE/FAMEX optimization backend.
"""

import numpy as np
from ase.constraints import FixInternals


class FrozenInternals(FixInternals):
    """Project coupled internal coordinates without moving frozen atoms."""

    def __init__(self, frozen=(), **kwargs):
        super().__init__(**kwargs)
        self.frozen = list(frozen)

    def adjust_positions(self, atoms, newpositions):
        for _ in range(500):
            previous = newpositions.copy()
            super().adjust_positions(atoms, newpositions)
            newpositions[self.frozen] = atoms.positions[self.frozen]
            if np.max(np.abs(newpositions - previous)) < 1e-9:
                return
        raise ValueError("Frozen atoms and internal-coordinate constraints cannot be satisfied together")

    def adjust_forces(self, atoms, forces):
        super().adjust_forces(atoms, forces)
        forces[self.frozen] = 0

    def get_removed_dof(self, atoms):
        return super().get_removed_dof(atoms) + 3 * len(self.frozen)


def coupled_famex_constraints(specs):
    """Build one ASE object rather than sequential, conflicting FixInternals."""
    frozen, bonds, angles, dihedrals = [], [], [], []
    groups = {'fixinternals_bond': bonds, 'fixinternals_angle': angles, 'fixinternals_dihedral': dihedrals}
    for spec in specs.split(';'):
        fields = spec.strip().split()
        indices = [int(value) for value in fields[1].split(',')]
        if fields[0] == 'fix':
            frozen.extend(indices)
        else:
            value = float(fields[2].split('=', 1)[1])
            groups[fields[0]].append([value, indices])
    return [FrozenInternals(frozen=sorted(set(frozen)), bonds=bonds,
                            angles_deg=angles, dihedrals_deg=dihedrals)]
