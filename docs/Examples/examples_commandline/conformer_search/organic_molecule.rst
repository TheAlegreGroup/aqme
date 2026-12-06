.. |quinine_chemdraw| image:: ../../images/Quinine_chemdraw.png
   :width: 400

.. |quinine_3D| image:: ../../images/Quinine-3D-balls.png
   :width: 400


Organic Molecule generated from SMILES
======================================

In the following examples we will be generating conformations of the 
quinine molecule. 

+------------------------------------------------------------------------------+
|                         .. centered:: **SMILES**                             |
+------------------------------------------------------------------------------+
| .. centered:: COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O  |
+----------------------------------------+-------------------------------------+
|          |quinine_chemdraw|            |              |quinine_3D|           |
+----------------------------------------+-------------------------------------+

Conformer Generation
--------------------

.. code :: shell

    python -m aqme --csearch --smi "COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O" --destination quinine_folder --name quinine

CSEARCH uses RDKit by default, so ``--program rdkit`` can be omitted. The base
name of the output files is set to 'quinine'. To use CREST instead, specify
``--program crest``.

At this point we will have a new folder already created named 'quinine_folder' 
that contains a file named quinine_rdkit.sdf that contains all the conformers
generated. 

Minimizing the conformations
----------------------------

Back to our conformers generated using rdkit we might be interested in running 
an energy minimization using GFN2-xTB through TBLITE. CMIN uses FAMEX for this
step; install it with ``python -m pip install famex`` if needed.

.. code:: shell

   python -m aqme --cmin --files "quinine_folder/*.sdf" --program xtb --destination quinine_xtb

Here 'destination' is the folder where the new optimized geometries will be 
generated, 'files' is a list of files that we want to minimize and 'program'
selects the ``xtb`` backend, which maps to TBLITE. The optimized conformers are
saved in ``quinine_xtb/quinine_rdkit.sdf``.

Add ``--freq`` to calculate vibrational frequencies at the final saved
geometries, after filtering and clustering. This analysis does not optimize
the structures again. ``quinine_xtb/frecuencies.dat`` identifies the SDF file
and its record number (starting at 1) for each successful frequency calculation.

.. warning:: 

   Please notice that shell wildcard arguments need to be provided as strings.
   :code:`--files "quinine_folder/*.sdf"` should be provided instead of 
   :code:`--files quinine_folder/*.sdf`. This feature might change in future to 
   follow the usual conventions. 


Using csv files as input
------------------------

Another way of providing the molecule to the program is by writing it into a csv
file. Lets asume we have in our working directory the file 'ML_test.csv' with the 
following contents: 

.. highlight:: none

::

   code_name,SMILES
   quinine,COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O

.. highlight:: default

With this file we can run the same conformer search that we run at the beggining
with the following code: 

.. code:: shell

   python -m aqme --csearch --input ML_test.csv --destination quinine_folder


Using csv files allows specifying multiple molecules by their SMILES string in a
single file and facilitates the reusability of the code. If we change the 
contents of 'ML_test.csv' to: 

.. highlight:: none

:: 

   code_name,SMILES
   methane,C
   ethane,CC
   propane,CCC
   butane,CCCC
   pentane,CCCCC

.. highlight:: default

We can re-run the exact same code, and we will end with the conformers of each 
one of these molecules in the same directory. If we want to have them in a 
different folder we can simply change the destination: 

.. code:: shell

   python -m aqme --csearch --input ML_test.csv --destination alkanes_folder

