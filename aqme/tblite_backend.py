"""Direct GFN2-xTB refinement with TBLITE and ASE, without ML dependencies.

Use explicit charge and multiplicity, ASE L-BFGS minima optimization, a
finite-difference Hessian and restricted-step P-RFO transition-state steps.
The protocol is checked against FAMEX 0.6.0 and independent ASE/TBLITE calls.
Import this module lazily, after CMIN has checked backend dependencies.
"""

import numpy as np
from ase.optimize import LBFGS
from ase.vibrations import VibrationsData
from tblite.ase import TBLite

from aqme.ase_constraints import constraints_from_specs


def create_calculator(charge, mult):
    """Pass the resolved molecular state explicitly, including zero/singlet."""
    return TBLite(
        method="GFN2-xTB", charge=int(charge), multiplicity=int(mult),
        accuracy=1.0, electronic_temperature=300.0, max_iterations=250,
        initial_guess="sad", mixer_damping=0.4, cache_api=True, verbosity=0,
    )


def optimize(atoms, charge, mult, constraints, target, fmax, steps):
    """Return the same result contract as the other CMIN backends."""
    atoms.calc = create_calculator(charge, mult)
    atoms.set_constraint(constraints_from_specs(constraints))
    if target == "ts":
        converged = optimize_ts(atoms, fmax, steps)
    elif target in ("minima", "min"):
        # Use ASE's default L-BFGS step size, as in the FAMEX reference.
        with LBFGS(atoms, logfile=None) as optimizer:
            converged = optimizer.run(fmax=fmax, steps=steps)
    else:
        raise ValueError(f"Unsupported optimization target: {target}")
    return {"optimized_atoms": atoms, "converged": bool(converged)}


def numerical_hessian(atoms, delta=0.01):
    """Five-point force differences with fourth-order Richardson extrapolation.

    Displacements bypass position constraints, as in the former frequency
    implementation; forces still use ASE's constraint projection for TS runs.
    Restore coordinates even when a displaced calculation fails.
    """
    positions = atoms.get_positions()
    ncoords = positions.size
    hessian = np.empty((ncoords, ncoords))

    def derivative(coordinate, step):
        forces = []
        # Preserve the evaluation order of the reference implementation.
        for offset in (-2, -1, 1, 2):
            displaced = positions.copy()
            displaced.flat[coordinate] += offset * step
            atoms.set_positions(displaced, apply_constraint=False)
            forces.append(atoms.get_forces().ravel())
        minus2, minus, plus, plus2 = forces
        return (plus2 - 8 * plus + 8 * minus - minus2) / (12 * step)

    try:
        for coordinate in range(ncoords):
            coarse = derivative(coordinate, delta)
            fine = derivative(coordinate, delta / 2)
            hessian[:, coordinate] = (16 * fine - coarse) / 15
    finally:
        atoms.set_positions(positions, apply_constraint=False)
    if not np.isfinite(hessian).all():
        raise ValueError("TBLITE returned a non-finite Hessian")
    return (hessian + hessian.T) / 2


def translation_rotation_basis(atoms):
    """Remove only independent rigid-body motions, including linear cases."""
    positions = atoms.get_positions() - atoms.get_center_of_mass()
    modes = []
    for axis in np.eye(3):
        mode = np.tile(axis, len(atoms))
        modes.append(mode / np.linalg.norm(mode))
    if len(atoms) >= 2:
        for axis in np.eye(3):
            rotation = np.cross(axis, positions).ravel()
            if np.linalg.norm(rotation) > 1e-12:
                modes.append(rotation / np.linalg.norm(rotation))
    basis = np.column_stack(modes)
    left, singular_values, _ = np.linalg.svd(basis, full_matrices=False)
    tolerance = max(basis.shape) * np.finfo(float).eps * singular_values[0]
    rank = np.count_nonzero(singular_values > tolerance)
    if rank == basis.shape[1]:
        # Retain the established numerical path for full-rank geometries.
        return np.linalg.qr(basis)[0]
    # Rotations about three axes are dependent for a linear molecule.
    # Unpivoted QR otherwise invents an extra direction, projecting out a
    # physical stretch from the Hessian and the transition-state gradient.
    return left[:, :rank]


def project_hessian(hessian, basis):
    projector = np.eye(hessian.shape[0]) - basis @ basis.T
    return projector @ hessian @ projector


def calculate_frequencies(atoms, charge, mult):
    """Analyze the saved geometry without relaxing it or freezing its modes."""
    atoms.calc = create_calculator(charge, mult)
    hessian = project_hessian(numerical_hessian(atoms), translation_rotation_basis(atoms))
    vibrations = VibrationsData.from_2d(atoms, hessian, indices=list(range(len(atoms))))
    complex_frequencies = vibrations.get_frequencies()
    frequencies = np.where(np.abs(complex_frequencies.imag) > np.abs(complex_frequencies.real),
                           -np.abs(complex_frequencies.imag), complex_frequencies.real)
    modes = vibrations.get_modes(all_atoms=False).reshape(len(frequencies), -1).T
    if len(atoms) == 1:
        nfree = 3
    elif len(atoms) == 2 or np.min(atoms.get_moments_of_inertia()) < 1e-6:
        nfree = 5
    else:
        nfree = 6
    order = np.argsort(np.abs(frequencies))
    keep = order[nfree:].tolist()
    # Keep significant imaginary modes even if a soft vibration is present.
    for index in order[:nfree]:
        if frequencies[index] < -50:
            nonnegative = [i for i in keep if frequencies[i] >= 0]
            if nonnegative:
                replace = min(nonnegative, key=lambda i: abs(frequencies[i]))
                keep[keep.index(replace)] = index
    return frequencies[keep], modes[:, keep]


def optimize_ts(atoms, fmax, steps):
    """Restricted-step P-RFO checked against the FAMEX 0.6.0 protocol."""
    from aqme._prfo import compute_restricted_prfo_step, compute_step_quality, adjust_trust_radius

    position = atoms.get_positions().ravel()
    energy = float(atoms.get_potential_energy())
    trust, alpha, mode = 0.02, 1.0, None

    def converged():
        return bool(np.max(np.linalg.norm(atoms.get_forces(), axis=1)) < fmax)

    # The reference RFO counts the initial geometry as the first iteration.
    for _ in range(1, steps):
        atoms.set_positions(position.reshape(-1, 3))
        basis = translation_rotation_basis(atoms)
        gradient = -atoms.get_forces().ravel()
        gradient -= basis @ (basis.T @ gradient)
        hessian = project_hessian(numerical_hessian(atoms), basis)
        result = compute_restricted_prfo_step(gradient, hessian, trust, mode, alpha)
        mode, alpha = result.transition_mode, result.alpha
        step_size = float(np.linalg.norm(result.step))
        if step_size < 1e-12:
            break
        candidate = position + result.step
        atoms.set_positions(candidate.reshape(-1, 3))
        candidate_energy = float(atoms.get_potential_energy())
        change = candidate_energy - energy
        quality = compute_step_quality(change, result.predicted_energy_change)
        trust = adjust_trust_radius(trust, quality, step_size, 0.001, 0.06)
        if quality < -1 and abs(change) > 10:
            atoms.set_positions(position.reshape(-1, 3))
        else:
            position, energy = candidate, candidate_energy
        if converged():
            atoms.set_positions(position.reshape(-1, 3))
            return True
    success = converged()
    atoms.set_positions(position.reshape(-1, 3))
    return success
