Atom numbering and mapped hydrogens
===================================

Atom-map labels identify atoms independently of their position in a SMILES,
SDF record or coordinate block. For example, ``[Cl:7][Ir:1][Br:19]`` identifies
Ir with label ``1`` even though it is the second coordinate row. Labels must
be unique positive integers; they need not be consecutive.

User-facing conventions
-----------------------

* CSEARCH ``constraints_atoms``, ``constraints_dist``, ``constraints_angle``
  and ``constraints_dihedral`` refer to atom-map labels in mapped SMILES/SDFs.
  Unmapped 3D inputs cannot use these options; add atom maps first.
* CSEARCH ``freeze`` uses atom-map labels for SDF input and one-based
  coordinate rows for XYZ input. Exactly the supplied atoms remain frozen
  through RacerTS generation and AQME post-minimization. RacerTS receives
  zero-based indices internally. ``freeze`` is incompatible with CREST.
* CMIN constraints use map labels when the SDF has atom maps. For an entirely
  unmapped SDF, they use zero-based coordinate rows. Partially mapped SDFs do
  not fall back to positional indices for labels that are missing.
* QDESCP ``qdescp_atoms=['1', '2']`` selects atom-map labels when the SDF has
  maps. For XYZ or entirely unmapped SDF inputs, numbers select one-based atom
  positions from the input records; AQME preserves these identities on private
  copies through optimization and descriptor averaging. Partially mapped SDFs
  require the requested labels and never fall back to positions. CSV/SMILES
  inputs require explicit atom maps for numeric selections.
  For example, ``qdescp_atoms=[1, 2]`` selects the first two coordinate rows
  of an XYZ, including explicit H atoms in the count. Multi-frame XYZs must
  retain the same atom ordering in every frame. Numeric selections work with
  both ``geom_opt=True`` and ``geom_opt=False``; original files are unchanged.
  ``qdescp_atoms=['Ir']`` or a SMARTS
  pattern selects the matched atoms; multiple occurrences of a pattern are
  reported and omitted rather than choosing an arbitrary occurrence.

Constraint targets follow the atom identifiers: for example,
``constraints_dist=[[7,19,1.5]]`` fixes their separation in Angstrom,
``constraints_angle=[[7,19,31,110]]`` fixes an angle in degrees, and
``constraints_dihedral=[[7,19,31,43,60]]`` fixes a dihedral in degrees.
``constraints_atoms=[7]`` freezes the Cartesian position of map label 7.

RDKit and ASE use zero-based indices internally. AQME converts to one-based
positions when writing CREST constraints or calling MORFEUS geometry APIs.
CMIN resolves constraints for each SDF record independently. QDESCP aligns
conformers to a common mapped graph before averaging atomic arrays and uses
a separate structure for each conformer's atom selections. Unmapped,
symmetry-equivalent atoms do not carry a user-defined individual identity;
map them explicitly when that distinction matters.

Mapped hydrogen atoms
---------------------

Explicit numbered hydrogens are supported, including ``C(O[H:1])(C)`` and
``CCO[H:1]``. Both contain ethanol with nine explicit atoms after hydrogens are
added. Label ``1`` belongs to the oxygen-bound H. Its coordinate row can change
between representations; its label and connectivity must not.
Identical CSV rows can reuse an ensemble while preserving its existing labels.
Different representations containing numbered H atoms are generated separately
so AQME does not guess between symmetry-equivalent hydrogens in a shared ensemble.

.. code-block:: shell

   python -m aqme --csearch --smi "C(O[H:1])(C)" --name ethanol
   python -m aqme --qdescp --files "CSEARCH/ethanol_rdkit.sdf" --qdescp_atoms "[1]"

Keep the atom maps in SDF files exchanged between modules. AQME preserves maps
through CREST's XYZ round trip and preserves existing labels during haptic
bookkeeping. Labels above 999 require SDF V3000; AQME selects it automatically
instead of allowing the V2000 map field to truncate the label. Other software
used to edit/export these structures must also preserve the maps.

QPREP and QCORR
---------------

QPREP preserves coordinate order but does not translate map labels inside
``qm_input`` or ``qm_end``. These are native QM input text: Gaussian
ModRedundant atom numbers start at 1; ORCA constraint atom numbers start at 0.
Use the rows in the generated QM coordinate block. For a C/O pair in the
first two rows, Gaussian uses ``B 1 2 F`` and ORCA uses ``{ B 0 1 C }``.
ORCA blocks supplied through ``qm_end`` are written after the geometry terminator.
QCORR passes an explicitly supplied ``qm_end`` to the corrected input; atom
maps cannot be recovered automatically from ordinary QM output coordinates.

QCORR frequency displacements use each atom's corresponding normal-mode
vector. Ordinary isomerization checks compare molecular connectivity even
when rows are reordered. The optional CSV ``TS_atom_idx`` exclusion uses
zero-based coordinate rows; keep its reference ordering unchanged.

Regression coverage
-------------------

``test_atom_identity_boundaries.py`` covers map/position conversions, mapped
H and isotopes, first/last atoms, all constraint types, CMIN backends, reordered
ensembles, duplicate/invalid labels, metadata, SDF serialization, descriptor
assignment, QPREP and QCORR. ``test_atom_identity_native.py`` also checks the
real RacerTS API, FAMEX/ASE optimizations, native xTB atomic values and CREST
output. Optional native tests require the corresponding installed programs.

CircleCI runs these tests and deliberately introduces representative numbering,
conformer-selection, hydrogen-removal and map-truncation faults in disposable
copies. The mutation smoke check fails unless the regression tests detect them.
