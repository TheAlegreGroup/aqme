===============================
Optimization with MLIPs and xTB
===============================

CMIN optimizes molecular geometries using machine-learning interatomic
potentials (MLIPs) or xTB. Start from a SMILES string, a CSV of SMILES, or
existing 3D structures. SMILES inputs automatically run RDKit/CSEARCH first;
3D inputs go directly to optimization.

Choosing an optimization method
-------------------------------

We recommend **UMA** when its dependencies and model access are available
and the model is suitable for your molecules.
Choose **xTB** for a semiempirical alternative.

.. list-table:: Available CMIN backends
   :header-rows: 1
   :widths: 25 75

   * - ``program``
     - Optimization method
   * - ``"uma"``
     - UMA through FAMEX (recommended when available).
   * - ``"mace"``
     - MACE through FAMEX (recommended when UMA is unavailable).
   * - ``"aimnet2"``
     - AIMNet2 through FAMEX.
   * - ``"orb"``
     - ORB through FAMEX.
   * - ``"so3lr"``
     - SO3LR through FAMEX.
   * - ``"xtb"`` or ``"tblite"``
     - GFN2-xTB through TBLITE/ASE (default: ``"xtb"``).

Install AQME and the selected backend's dependencies as described in
:doc:`Installation </Quickstart/setup>`. MLIPs require FAMEX and the
corresponding model's dependencies; xTB/TBLITE does not require FAMEX.

.. note::

   **Register for UMA before running the examples with** ``program="uma"``:

   1. Create a `Hugging Face account <https://huggingface.co/join>`__.
   2. Visit the `UMA model page <https://huggingface.co/facebook/UMA>`__,
      accept the terms and request access. Wait until access is granted.
   3. Create a `read token <https://huggingface.co/settings/tokens>`__ with
      permission to read public gated repositories you can access.
   4. In your AQME/FAMEX environment, install UMA's dependencies and log in
      from a terminal, pasting the token when prompted:

      .. code:: shell

         python -m pip install fairchem-core huggingface_hub
         hf auth login

   See the `FAIR Chemistry setup instructions
   <https://facebookresearch.github.io/fairchem/ase-calculator/>`__ for details.
   If UMA access or installation is unavailable, replace ``program="uma"``
   with ``program="mace"`` in any example below, after installing MACE's
   dependencies. Use separate environments for UMA and MACE, as explained
   in :doc:`Installation </Quickstart/setup>`.

Examples by input type
----------------------

Run each example from the folder containing its input files. Each tab is
independent and includes the required import.

.. tabs::

   .. tab:: 1. SMILES + name

      **Input:** ethanol as ``CCO``, with the name ``ethanol``.

      **Python (Jupyter Notebook):**

      .. code:: python

         from aqme.cmin import cmin

         cmin(
             smi="CCO",
             name="ethanol",
             program="uma",
             destination="optimized_smiles"
         )

      **Outputs:**

      - CSEARCH generates the initial conformers automatically.
      - Optimized, filtered conformers: ``optimized_smiles/ethanol_rdkit_uma.sdf``.
      - Optimized conformers before filtering:
        ``optimized_smiles/All_confs/ethanol_rdkit_uma_all_confs.sdf``.

   .. tab:: 2. CSV of SMILES

      **Input CSV:** save this text as ``molecules.csv`` in your working folder.
      Both ``code_name`` and ``SMILES`` columns are required; use a unique
      ``code_name`` for each molecule.

      .. code:: text

         code_name,SMILES
         ethanol,CCO
         propanol,CCCO

      **Python (Jupyter Notebook):**

      .. code:: python

         from aqme.cmin import cmin

         cmin(
             input="molecules.csv",
             program="uma",
             destination="optimized_csv"
         )

      **Outputs:**

      - CSEARCH generates conformers for each row automatically.
      - Optimized, filtered conformers:
        ``optimized_csv/ethanol_rdkit_uma.sdf`` and
        ``optimized_csv/propanol_rdkit_uma.sdf``.
      - Optimized conformers before filtering: ``optimized_csv/All_confs/``.

   .. tab:: 3. 3D files (SDF/XYZ)

      **Input:** an existing ``ethanol.sdf`` file with one or more 3D conformers.

      **Python (Jupyter Notebook):**

      .. code:: python

         from aqme.cmin import cmin

         cmin(
             files="ethanol.sdf",
             program="uma",
             destination="optimized_sdf"
         )

      **Outputs:**

      - Optimized, filtered conformers: ``optimized_sdf/ethanol_uma.sdf``.
      - Optimized conformers before filtering:
        ``optimized_sdf/All_confs/ethanol_uma_all_confs.sdf``.

      **From XYZ instead:** place your ``ethanol.xyz`` file in the working folder.

      .. code:: python

         from aqme.cmin import cmin

         cmin(
             files="ethanol.xyz",
             program="uma",
             destination="optimized_xyz"
         )

      XYZ inputs are converted with Open Babel automatically. Results are
      saved as ``optimized_xyz/ethanol_uma.sdf``, with all optimized conformers
      in ``optimized_xyz/All_confs/``.

      To process several files, use ``files="structures/*.sdf"`` or
      ``files="structures/*.xyz"``. No CSEARCH step is needed for 3D inputs.

   .. tab:: 4. Use xTB instead

      **Input:** the same SMILES, CSV or 3D files as in the other tabs.
      Select ``program="xtb"`` to use GFN2-xTB through TBLITE.

      **Python (Jupyter Notebook):**

      .. code:: python

         from aqme.cmin import cmin

         cmin(
             smi="CCO",
             name="ethanol",
             program="xtb",
             destination="optimized_xtb"
         )

      **Outputs:**

      - Optimized, filtered conformers: ``optimized_xtb/ethanol_rdkit_xtb.sdf``.
      - Optimized conformers before filtering: ``optimized_xtb/All_confs/``.

      To optimize the CSV or 3D inputs with xTB, replace ``program="uma"``
      with ``program="xtb"`` in the corresponding example.

.. note::

   Output filenames include the selected method: choosing ``program="mace"``
   changes the ``_uma`` suffix to ``_mace``. For SMILES/CSV inputs, initial
   conformers are saved in a ``CSEARCH`` folder next to the destination;
   subsequent runs use ``CSEARCH_1``, ``CSEARCH_2``, etc. as needed.
   Set ``charge`` and ``mult`` when you need to specify the molecular state;
   CSV inputs can also include these columns. See
   :doc:`Charge and multiplicity </Quickstart/charge_mult>` for details.
