.. aqme-banner-start

.. |aqme_banner| image:: ../Logos/AQME_logo.jpg

|aqme_banner|

.. aqme-banner-end

.. badges-start

.. |CircleCI| image:: https://img.shields.io/circleci/build/github/TheAlegreGroup/aqme?label=Circle%20CI&logo=circleci
   :target: https://app.circleci.com/pipelines/github/TheAlegreGroup/aqme

.. |Codecov| image:: https://img.shields.io/codecov/c/github/TheAlegreGroup/aqme?label=Codecov&logo=codecov
   :target: https://codecov.io/gh/TheAlegreGroup/aqme

.. |Downloads| image:: https://img.shields.io/pepy/dt/aqme?label=Downloads&logo=pypi
   :target: https://www.pepy.tech/projects/aqme

.. |ReadtheDocs| image:: https://img.shields.io/readthedocs/aqme?label=Read%20the%20Docs&logo=readthedocs
   :target: https://aqme.readthedocs.io
   :alt: Documentation Status

.. |PyPI| image:: https://img.shields.io/pypi/v/aqme
   :target: https://pypi.org/project/aqme/

|CircleCI|
|Codecov|
|Downloads|
|ReadtheDocs|
|PyPI|

.. badges-end

.. checkboxes-start

.. |check| raw:: html

    <input checked=""  type="checkbox">

.. |check_| raw:: html

    <input checked=""  disabled="" type="checkbox">

.. *  raw:: html

    <input type="checkbox">

.. |uncheck_| raw:: html

    <input disabled="" type="checkbox">

.. checkboxes-end

================================================
Automated Quantum Mechanical Environments (AQME)
================================================

.. contents::
   :local:

What is AQME?
-------------

.. introduction-start

The code is an ensemble of automated QM workflows that can be run through 
jupyter notebooks, command lines and yaml files. Some of the most popular 
workflows include:

   *  RDKit- and CREST-based conformer generator leading to 
      ready-to-submit QM input files starting from individual files or SMILES 
      databases  
   *  Post-processing of QM output files to fix convergence errors, 
      extra imaginary frequencies, unfinished jobs, duplicates and error 
      terminations, as well as to detect spin contamination, isomerization issues, 
      and more optimization problems  
   *  Analysis of homogeneity of QM calculations (same level of theory, 
      grid size, program and version, solvation models, etc)  
   *  Generation of xTB, DFT and RDKit descriptors in json and csv files 
      that are ready to use in machine-learning models or used to predict 
      NMR spectra  
   *  More other useful workflows  

Don't miss out the latest hands-on tutorials from our 
`YouTube channel <https://www.youtube.com/channel/UCHRqI8N61bYxWV9BjbUI4Xw>`_  

.. introduction-end

.. installation-start

Installation
------------

AQME and its standard dependencies can be installed together using the provided
**YAML environment file**. Install conda first if needed, as explained in the
"Users with no Python experience" section.

**1.** Download `env_aqme.yaml <https://github.com/TheAlegreGroup/aqme/blob/jv_branch/environment/env_aqme.yaml>`__
using GitHub's **Download raw file** button.

**2.** Open an Anaconda Prompt (Windows) or a terminal (macOS/Linux) and navigate
to the folder where you saved ``env_aqme.yaml``.

**3.** Create the conda environment from the YAML file and activate it:

.. code-block:: shell

   conda env create -f env_aqme.yaml
   conda activate aqme

**4.** Check that AQME and Open Babel are installed correctly:

.. code-block:: shell

   python -m aqme -h
   obabel -V
   xtb --version

.. note::

   The environment file installs Python 3.14, the latest published AQME release,
   Open Babel, xTB 6.8.0, and TBLITE with its Python bindings. Its conda
   packages come from conda-forge, and ``nodefaults`` excludes the defaults
   channels. This avoids mixing incompatible runtime libraries that can cause
   Open Babel DLL errors on Windows.

   For additional conda packages, keep using
   ``conda install --override-channels -c conda-forge PACKAGE``. Create a fresh
   environment when switching from an existing mixed-channel installation.

   Conda installs the required Fortran runtime libraries automatically. The
   ``libgfortran=14.2.0`` workaround for xTB 6.7.1 is unnecessary with xTB 6.8.0:
   the `upstream formatting fix <https://github.com/grimme-lab/xtb/pull/1278>`__
   is included in the `6.8.0 release <https://github.com/grimme-lab/xtb/releases/tag/v6.8.0>`__.
   A separate Fortran compiler installation is not required for these conda packages.

If you cloned the repository, run the following command from its root instead
of downloading the file separately:

.. code-block:: shell

   conda env create -f environment/env_aqme.yaml
   conda activate aqme

The YAML file installs the published AQME package. To run the checked-out source
(for example, when testing ``jv_branch``), install it after activating the environment:

.. code-block:: shell

   python -m pip install -e .

To update to the latest published AQME release:

.. code-block:: shell

   conda activate aqme
   python -m pip install --upgrade aqme

Installation of extra requirements
++++++++++++++++++++++++++++++++++

The YAML environment includes the xTB executable, TBLITE, and the TBLITE Python
bindings. CMIN with ``xtb``/``tblite`` and QDESCP's default geometry
optimization (``geom_opt=True``) use TBLITE directly through ASE, including
constraints, optional frequencies and transition-state refinement. ASE is an
AQME dependency; FAMEX is not required for these workflows.

FAMEX is required only for CMIN's optional ML backends (``aimnet2``, ``mace``,
``orb``, ``so3lr`` and ``uma``). Install FAMEX 0.6.0, then install the chosen backend's dependencies:

.. code-block:: shell

   python -m pip install famex==0.6.0

FAMEX depends on the native ``libmolsymm`` package. If no wheel matches the
Python version and operating system, pip builds it from source and needs a
`C++20 compiler <https://github.com/rlaplaza-lab/libmolsymm>`__. As checked on
6 December 2026, PyPI does not provide a Python 3.14 Windows wheel for
``libmolsymm``. Before installing FAMEX on this platform, install
`Microsoft C++ Build Tools <https://learn.microsoft.com/en-us/cpp/build/vscpp-step-0-installation>`__
with the **Desktop development with C++** workload. Open its developer prompt,
activate the AQME environment, and run the pip command above. On Debian/Ubuntu,
install ``build-essential`` before source builds; on macOS, install the Xcode
command line tools. CMake is provided by pip's isolated build dependencies.

QDESCP with ``geom_opt=False`` uses the supplied geometries without optimization.

CREST is an optional additional installation for workflows that require it
(macOS and Linux):

.. code-block:: shell 

   conda install -y --override-channels -c conda-forge crest=2.12

The removed runtime workaround applies to the old xTB optimizer. It is not a
general compatibility guarantee for every older CREST build. Avoid forcing
``libgfortran=14.2.0`` into the new environment, because xTB and TBLITE may require
newer runtimes. If an old environment has an explicit runtime pin, create a fresh
environment from the YAML file.

Optional CMIN machine-learning backends require their own dependencies.
For example, install MACE with:

.. code-block:: shell

   python -m pip install torch==2.15.0
   python -m pip install mace-torch==0.3.17 e3nn==0.4.4 lmdb==3.0.0

For AIMNet2, install ``torch``. Other supported backends (ORB, SO3LR, and UMA)
report their installation requirements when selected. Use separate environments
for MACE and UMA because their e3nn, NumPy, PyTorch and LMDB requirements
conflict. Installing UMA's ``fairchem-core`` in a MACE environment can replace
MACE's required ``e3nn==0.4.4`` and prevent its model from loading. Use the
MACE command above in an environment without ``fairchem-core``; the LMDB pin
provides a native Python 3.14 Windows wheel. After installing optional
dependencies, check the environment with ``python -m pip check``.

The YAML environment selects OpenBLAS for the native numerical libraries. On
Windows, this avoids loading MKL's OpenMP runtime alongside PyTorch's when
using TBLITE and ML backends in one Python process. To update an existing
environment that uses MKL, activate it and run:

.. code-block:: shell

   conda install --override-channels -c conda-forge "libblas=*=*openblas" "libcblas=*=*openblas"

.. installation-end 

.. note-start 

Users with no Python experience
-------------------------------

Installation of AQME (only once)
++++++++++++++++++++++++++++++++

You need a Python environment to install and run AQME. These are some suggested first steps:  

.. |br| raw:: html

   <br />

**1.** Install `Anaconda with Python 3 <https://docs.anaconda.com/free/anaconda/install>`__ for your 
operating system (Windows, macOS or Linux). Alternatively, if you're familiar with conda installers, 
you can install `Miniconda with Python 3 <https://docs.conda.io/projects/miniconda/en/latest/miniconda-install.html>`__ 
(requires less space than Anaconda).  


**2.** Open an Anaconda prompt (Windows users) or a terminal (macOS and Linux).


**3.** Download `env_aqme.yaml <https://github.com/TheAlegreGroup/aqme/blob/jv_branch/environment/env_aqme.yaml>`__
using GitHub's **Download raw file** button, then navigate to the folder where you saved it.


**4.** Create the environment, which installs AQME and its standard dependencies together:

.. code-block:: shell

   conda env create -f env_aqme.yaml


**5.** Activate the environment:

.. code-block:: shell

   conda activate aqme


**6.** Check the installation:

.. code-block:: shell

   python -m aqme -h
   obabel -V
   xtb --version


Using AQME through Jupyter Notebooks
++++++++++++++++++++++++++++++++++++

This is the recommended option, since Jupyter Notebooks can be easily shared and reused, and the resulting QM workflows become very transparent.


**7.** Open the Jupyter Notebook from your file browser with `Visual Studio Code <https://code.visualstudio.com/download>`__ (then, install the Jupyter Notebook extension), `Anaconda <https://docs.anaconda.com/free/anaconda/install>`__ or your favorite platform.


**8.** Run the code blocks inside the Jupyter Notebook, selecting the "aqme" environment when prompted.

.. note:: 
   There are many pre-defined Jupyter Notebooks available from GitHub in the `Example_workflows folder <https://github.com/TheAlegreGroup/aqme/tree/master/Example_workflows>`__.


Using AQME through the command line
+++++++++++++++++++++++++++++++++++

**7.** Open an Anaconda prompt (Windows users) or a terminal (macOS and Linux).


**8.** Activate the conda environment called "aqme" (:code:`conda activate aqme`).


**9.** Go to the folder where you want to run the program and have the input files, if any (using the "cd" command, i.e. :code:`cd C:/Users/test_aqme`).


**10.** Run AQME as explained in the Examples Command Line section.

.. note-end 

.. requirements-start

Requirements
------------

Python and Python libraries
+++++++++++++++++++++++++++

*  Python >= 3.14
*  pandas
*  Numpy
*  PyYAML
*  progress
*  cclib
*  cffi
*  ASE and TBLITE (default CMIN and QDESCP refinement); FAMEX (optional CMIN ML backends)
*  (opt) torch and the dependencies of the selected CMIN machine-learning backend

Other requirements
++++++++++++++++++

*  RDKit
*  Openbabel
*  TBLITE Python bindings and native library (default CMIN backend)
*  xTB 6.8.0 executable (included in the YAML environment)
*  (opt) CREST

.. requirements-end

.. workflows-start

Example Workflows
-----------------

The inputs to run pre-defined AQME end-to-end workflows are available in the 
"/Example_workflows/End-to-end_Workflows" folder. Choose the workflow and run the inputs.

Automated protocols for individual modules and tasks are provided in the 
"/Example_workflows" folder inside subfolders with the corresponding module names.

.. workflows-end

.. tests-start

Running the tests
-----------------

Requires the pytest library. 

.. code-block:: shell

   cd path/to/aqme/source/code
   python scripts/run_tests.py -v

Tests run in a disposable copy of the source and fixtures. The launcher prints
the external directory containing test reports; AQME execution outputs stay
outside the checkout.

.. tests-end

.. features-modules-start

Features and modules
--------------------

CSEARCH
+++++++

Module on charge of conformational sampling starting from multiple input types
(SMILES, csv, sdf, xyz, etc). Options:

RDKit is the default when ``program`` is omitted, both in Python calls and on
the command line. Select CREST with ``program='crest'`` or ``--program crest``.

RDKit-based conformational sampling
...................................

Faster sampling, suitable especially for unimolecular systems.

CREST-based conformational sampling
...................................

Slower sampling, suitable for all types of systems (including noncovalent 
complexes and constrained systems such as transition states)

CMIN
++++

Module used to refine conformers through geometry optimization with TBLITE/ASE
or optional FAMEX ML backends.
It accepts SDF files and XYZ files, which are converted to SDF with Open Babel.
Supported backends are:

   *  ``xtb`` (default) or ``tblite``: GFN2-xTB through TBLITE
   *  ``aimnet2``, ``mace``, ``orb``, ``so3lr``, or ``uma``: the corresponding machine-learning potential

Distance, angle, and dihedral constraints are supported. Use ``target='ts'``
for transition-state optimization and ``freq=True`` for vibrational analysis
of the conformers that survive filtering.

TBLITE receives both the resolved molecular charge and multiplicity. Earlier
FAMEX 0.5.0 runs did not pass the multiplicity to its TBLITE calculator. This
correction can change geometries and energies for nonstandard spin states in
both CMIN and QDESCP's internal refinement.

QPREP
+++++

Generator of input files for QM calculations. Options:  

   *  Gaussian  
   *  ORCA  

The PySCF example shows a separate PySCF script that uses AQME geometry-reading
utilities; PySCF is not a QPREP ``program`` option.


QCORR
+++++

cclib-based analyzer of output files from multiple QM programs. This module:  

   *  Separates normally terminated files with no errors, extra imaginary 
      frequencies, duplicates, isomerization to other systems and spin contamination  
   *  Automatically generates new QM input files to "fix" the different issues
      of the calculations with strategies that are optimal for each type of issue 
      (Gaussian and ORCA)  
   *  Checks that all the calculations are homogeneous (i.e. using the 
      same level of theory, same grid size, same program and version, 
      solvation model, etc)  

QDESCP
++++++

Descriptor generator from SMILES/CSV databases and SDF, PDB, or XYZ structures.
The default is ``program='xtb'``; omit ``program`` in Python calls or
``--program`` on the command line to use it.
The descriptor workflow combines:

   *  RDKit descriptors (i.e. number of polar H, number of aromatic rings, etc)  
   *  PTB and GFN2-xTB electronic descriptors through MORFEUS
   *  MORFEUS steric descriptors

Explicitly select ``program='nmr'`` (or ``--program nmr``) for the separate NMR
workflow, which reads conformer JSON files containing
Gaussian NMR data to obtain Boltzmann-averaged NMR shifts.

.. features-modules-end

Quickstart
----------

.. quickstart-start

Using AQME in Jupyter Notebooks
+++++++++++++++++++++++++++++++

There are multiple ready-to-use workflows presented as jupyter notebooks in the 
in the aqme repository in 
`Example_Workflows  <https://github.com/TheAlegreGroup/aqme/tree/master/Example_workflows>`__ 
folder. Some examples are: 

  * CSEARCH_CMIN_conformer_generation folder --> CSEARCH/CMIN conformational 
    sampling from SMILES and creation of QM input files  
  * QCORR_processing_QM_outputs --> QCORR analysis of Gaussian output files, 
    generation of JSON files with all the information and creation of new QM input 
    files  
  * QPREP_generating_input_files --> QPREP preparation of input files for 
    Gaussian and ORCA from LOG/OUT, SDF and JSON files

.. note::
   
   For a more examples please see the 'Examples/Examples Python' section 
   in our `ReadtheDocs <https://aqme.readthedocs.io>`__ page. 

Using AQME through the command line
+++++++++++++++++++++++++++++++++++

CSEARCH examples
................

Conformer generation with one SMILES and name using RDKit (the default):

.. code-block:: shell

   python -m aqme --csearch --smi "CCC" --name propane

To use CREST instead, add ``--program crest``. Explicitly selecting
``--program rdkit`` is also supported.

Conformer generation with multiple SMILES and names (i.e. from a database in CSV format):

.. code-block:: shell

   python -m aqme --csearch --input FILENAME.csv

.. note:: 
   
   The csv file must contain the list of SMILES in a column called "SMILES" and 
   the corresponding names in a column called "code_name" 
   (see Example_workflows for more information)

CMIN examples
................

Geometry optimization with GFN2-xTB through TBLITE (``--program xtb`` or
``--program tblite``), using SDF or XYZ input files:

.. code-block:: shell

   python -m aqme --cmin --program xtb --files "*.sdf"

Other supported CMIN backends are ``aimnet2``, ``mace``, ``orb``, ``so3lr``, and
``uma``. Install their dependencies before selecting them.

QPREP examples
..............

Input file generation from SDF, JSON and LOG/OUT files (replace "\*.sdf" for the corresponding format):

.. code-block:: shell

   python -m aqme --qprep --program gaussian --qm_input "M062x def2tzvp opt freq" --files "*.sdf"

QCORR examples
..............

Analysis of Gaussian output files and JSON file generation:  

.. code-block:: shell

   python -m aqme --qcorr --program gaussian --freq_conv "opt=(calcfc,maxstep=5)" --files "*.log"

.. quickstart-end

Extended documentation
----------------------

More detailed examples, an API reference and the extended list of currently 
avaliable parameters can be found at 
`https://aqme.readthedocs.io <https://aqme.readthedocs.io>`__ 

Developers and help desk
------------------------

.. developers-start 

List of main developers and contact emails:  

*  Juan V. Alegre-Requena [
   `ORCID <https://orcid.org/0000-0002-0769-7168>`__ , 
   `Github <https://github.com/jvalegre>`__ , 
   `email <jv.alegre@csic.es>`__ ]
   main developer of the CSEARCH, CMIN, QCORR, QPREP and QDESCP modules.  
*  Shree Sowndarya S. V. [
   `ORCID <https://orcid.org/0000-0002-4568-5854>`__ , 
   `Github <https://github.com/shreesowndarya>`__ , 
   `email <svss@colostate.edu>`__]
   main developer of the CSEARCH, CMIN and QDESCP modules. 
*  Raúl Pérez-Soto [
   `ORCID <https://orcid.org/0000-0002-6237-2155>`__ ,
   `Github <https://github.com/rperezsoto>`__ ,
   `email <rperezsoto.research@gmail.com>`__ ] 
   worked in refactoring the code and creating the documentation.
*  Brenda Manzanilla [
   `webpage <https://orcid.org/0000-0001-5955-6079>`__ ,
   `Github <https://github.com/ManzanillaB>`__ , 
   `email <iqmanzanilla@gmail.com>`__] 
   developer of the QDESCP module.
*  Turki Alturaifi [
   `webpage <https://www.chem.pitt.edu/person/turki-alturaifi>`__ ,
   `Github <https://github.com/turkiAlturaifi>`__ , 
   `email <tma53@pitt.edu>`__] 
   worked in benchmarking the parameters for RDKit-based conformer generation. 
*  Robert S. Paton [
   `ORCID <https://orcid.org/0000-0002-0104-4166>`__ ,
   `Github <https://github.com/bobbypaton>`__ , 
   `email <robert.paton@colostate.edu>`__]
   research group supervisor and code advisor.

For suggestions and improvements of the code (greatly appreciated!), please 
reach out through the issues and pull requests options of Github.

.. developers-end

License
-------

.. license-start 

AQME is freely available under an `MIT License <https://opensource.org/licenses/MIT>`_  

.. license-end

Reference
---------

.. reference-start

If you use any of the AQME modules, please include this citation:  
  * Alegre-Requena, J. V.; Sowndarya, S.; Pérez-Soto, R.; Alturaifi, T.; Paton, R. AQME: Automated Quantum Mechanical Environments for Researchers and Educators. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2023**, *13*, e1663. (DOI: 10.1002/wcms.1663)  
  
If you use QDESCP for descriptor generation, please cite:  
  * Dalmau, D; Jacot-Descombes, L.; Kalikadien, A.; Manzanilla, B.; Pidko, E. A.; Jorner, K.; Sigman, M. S.; Alegre-Requena, J. V. Cost-Effective Quantum-Mechanical Workflows for Molecular Machine Learning. *ACS Catal.* **2026**, *16*, 12565-12574. (DOI: 10.1021/acscatal.6c02583)  
  
Additionally, please include the corresponding references for the following programs:  
  * If you used CSEARCH with RDKit methods: `RDKit <https://www.rdkit.org/>`__ 
  * If you used CSEARCH with CREST methods: `CREST <https://crest-lab.github.io/crest-docs/>`__ 
  * If you used CMIN with an ML backend: `FAMEX <https://github.com/rlaplaza-lab/famex>`__ and the selected backend/model
  * If you used CMIN with ``xtb`` or ``tblite``: `xTB <https://xtb-docs.readthedocs.io/en/latest/contents.html>`__ and `TBLITE <https://tblite.readthedocs.io/>`__
  * If you used QCORR: `cclib <https://cclib.github.io/>`__ 
  * If you used QDESCP with xTB: `xTB <https://xtb-docs.readthedocs.io/en/latest/contents.html>`__ 

.. reference-end
