![](Logos/AQME_logo.jpg)
#
## <p align="center"> AQME (Automated Quantum Mechanical Environments)</p>



[![CircleCI](https://img.shields.io/circleci/build/github/TheAlegreGroup/aqme?label=Circle%20CI&logo=circleci)](https://app.circleci.com/pipelines/github/TheAlegreGroup/aqme)
[![Codecov](https://img.shields.io/codecov/c/github/TheAlegreGroup/aqme?label=Codecov&logo=codecov)](https://codecov.io/gh/TheAlegreGroup/aqme)
[![Downloads](https://img.shields.io/pepy/dt/aqme?label=Downloads&logo=pypi)](https://www.pepy.tech/projects/aqme)
[![Read the Docs](https://img.shields.io/readthedocs/aqme?label=Read%20the%20Docs&logo=readthedocs)](https://aqme.readthedocs.io/)
[![PyPI](https://img.shields.io/pypi/v/aqme)](https://pypi.org/project/aqme/)

## Documentation  
Full documentation with installation instructions, technical details and examples can be found in [Read the Docs](https://aqme.readthedocs.io).  

For constraints and atomic descriptors, see [atom numbering and mapped hydrogens](docs/Quickstart/atom_numbering.rst). Numeric QDESCP selections identify atom-map labels, including explicit H atoms such as `C(O[H:1])(C)`.

See [charge and multiplicity](docs/Quickstart/charge_mult.rst) for state inheritance and CLI overrides across modules. Explicit `--charge` and `--mult` take priority over CSV/SDF values.

Don't miss out the latest hands-on tutorials from our [YouTube channel](https://www.youtube.com/channel/UCHRqI8N61bYxWV9BjbUI4Xw)!  

## Recommended installation

1. Download [env_aqme.yaml](environment/env_aqme.yaml) using GitHub's **Download raw file** button.
2. Open an Anaconda Prompt (Windows) or a terminal (macOS/Linux) and navigate to the folder where you saved the file.
3. Create and activate the environment:

   ```bash
   conda env create -f env_aqme.yaml
   conda activate aqme
   ```

4. Check the installation:

   ```bash
   python -m aqme -h
   obabel -V
   xtb --version
   ```

The YAML file installs Python 3.14, the latest published AQME release, Open Babel, xTB 6.8.0, and TBLITE with its Python bindings. Conda installs the required Fortran runtime libraries automatically; the old `libgfortran=14.2.0` workaround is unnecessary for xTB 6.8.0. The file uses conda-forge with `nodefaults` to prevent mixing incompatible conda runtime libraries, including those used by Open Babel.

**CMIN with `xtb`/`tblite` and QDESCP's default geometry optimization use TBLITE directly through ASE.** FAMEX is required only for CMIN's optional ML backends (`aimnet2`, `mace`, `orb`, `so3lr`, and `uma`); install it with `python -m pip install famex==0.6.0` and install the selected model's dependencies. See the [installation documentation](https://aqme.readthedocs.io/en/latest/Quickstart/setup.html) for details.

CSEARCH uses RDKit by default: omit `--program` on the command line or `program` in Python calls. To use CREST, specify `--program crest` or `program='crest'`.

QDESCP uses `xtb` by default, so `--program xtb` or `program='xtb'` can also be omitted. For the NMR workflow, explicitly select `--program nmr` or `program='nmr'`.

For CMIN refinement, `--program xtb` uses GFN2-xTB through TBLITE. The supported backends are `xtb`, `tblite`, `aimnet2`, `mace`, `orb`, `so3lr`, and `uma`. Inputs can be SDF/XYZ files, a SMILES with a name, or a CSV with `SMILES` and `code_name` columns:

```bash
python -m aqme --cmin --smi "CCCCCC" --name hexane --program xtb --sample 30 --nprocs 4
python -m aqme --cmin --input molecules.csv --program mace --nprocs 4
```

CSV input is also accepted with `--files molecules.csv` or `--csv_name molecules.csv`. SMILES/CSV inputs first run RDKit/CSEARCH with the usual CSEARCH options and sampling settings (default `sample=25`). CSEARCH finishes before parallel minimization starts. Each CSV row keeps its name, charge, multiplicity, constraints, and sample setting; repeated SMILES with different names are retained. `SMILES_<name>` columns are supported as in CSEARCH. Generated conformers go into a fresh `CSEARCH` folder next to the CMIN destination (`CSEARCH_1`, etc. if necessary); minimized filenames and SDF names append the CMIN method to the CSEARCH stem, for example `NAME_rdkit_xtb`, `NAME_rdkit_mace`, or `NAME_crest_uma`. Both filtered and `All_confs` outputs follow this convention. The requested `xtb` label is retained even though TBLITE runs the optimization; explicit `tblite` input uses `_tblite`. Any requested prefix/suffix is applied once.

Direct TBLITE refinement explicitly uses both charge and multiplicity. This corrects FAMEX 0.5.0's omission of the multiplicity parameter; nonstandard-spin geometries and energies can therefore differ from earlier FAMEX-TBLITE runs.

If you cloned this repository, create the environment from its root with `conda env create -f environment/env_aqme.yaml`. To use the checked-out source after activating it, run `python -m pip install -e .` from the repository root.

For additional conda dependencies, use `conda install --override-channels -c conda-forge PACKAGE`. Optional CMIN machine-learning backends and CREST are described in the [installation documentation](https://aqme.readthedocs.io/en/latest/Quickstart/setup.html).

* Inexperienced users should visit the *Users with no Python experience* section in our [Read the Docs](https://aqme.readthedocs.io).

## Update the program

1. Activate the environment: `conda activate aqme`.
2. Update to the latest published release: `python -m pip install --upgrade aqme`.

## Developers and help desk
List of main developers and contact emails:  
  - [ ] [Juan V. Alegre-Requena](https://orcid.org/0000-0002-0769-7168), main developer of the CSEARCH, QCORR, QPREP and QDESCP modules. Contact: [jv.alegre@csic.es](mailto:jv.alegre@csic.es)  
  - [ ] [Shree Sowndarya S. V.](https://orcid.org/0000-0002-4568-5854), main developer of the CSEARCH, CMIN and QDESCP modules. Contact: [svss@colostate.edu](mailto:svss@colostate.edu)  
  - [ ] [Brenda Manzanilla](https://orcid.org/0000-0001-5955-6079), developer of the QDESCP module. Contact: [iqmanzanilla@gmail.com](mailto:iqmanzanilla@gmail.com)
  - [ ] [David Dalmau](https://orcid.org/0000-0002-2506-6546), developer of the QDESCP module. Contact: [ddalmau@unizar.es](mailto:ddalmau@unizar.es)  
  - [ ] [Turki Alturaifi](https://www.chem.pitt.edu/person/turki-alturaifi), worked in benchmarking the parameters for RDKit-based conformer generation. Contact: [tma53@pitt.edu](mailto:tma53@pitt.edu)  
  - [ ] [Raúl Pérez-Soto](https://orcid.org/0000-0002-6237-2155), worked in refactoring the code and creating the documentation. Contact: [Raul.Perez_Soto@colostate.edu](mailto:Raul.Perez_Soto@colostate.edu)  
  - [ ] [Robert S. Paton](https://orcid.org/0000-0002-0104-4166), code advisor and feedback. Contact: [robert.paton@colostate.edu](mailto:robert.paton@colostate.edu)  

For suggestions and improvements of the code (greatly appreciated!), please reach out through the issues and pull requests options of Github.  

## License
AQME is freely available under an [MIT](https://opensource.org/licenses/MIT) License  

## Reference
If you use any of the AQME modules, please include this citation:  
Alegre-Requena, J. V.; Sowndarya, S.; Pérez-Soto, R.; Alturaifi, T.; Paton, R. AQME: Automated Quantum Mechanical Environments for Researchers and Educators. *Wiley Interdiscip. Rev. Comput. Mol. Sci.* **2023**, *13*, e1663. (DOI: 10.1002/wcms.1663).  
  
If you use QDESCP for descriptor generation, please cite:  
Dalmau, D; Jacot-Descombes, L.; Kalikadien, A.; Manzanilla, B.; Pidko, E. A.; Jorner, K.; Sigman, M. S.; Alegre-Requena, J. V. Cost-Effective Quantum-Mechanical Workflows for Molecular Machine Learning. *ACS Catal.* **2026**, *16*, 12565-12574. (DOI: 10.1021/acscatal.6c02583)  
  
Additionally, please include the corresponding references for the following programs:  
  * If you used CSEARCH with RDKit methods or from SMILES: [RDKit](https://www.rdkit.org)  
  * If you used CSEARCH with CREST methods: [CREST](https://crest-lab.github.io/crest-docs)  
  * If you used CMIN with an ML backend: [FAMEX](https://github.com/rlaplaza-lab/famex) and the selected backend/model
  * If you used CMIN with `xtb` or `tblite`: [xTB](https://xtb-docs.readthedocs.io/en/latest/contents.html) and [TBLITE](https://tblite.readthedocs.io/)
  * If you used QCORR: [cclib](https://cclib.github.io/)  
  * If you used QDESCP with xTB: [xTB](https://xtb-docs.readthedocs.io/en/latest/contents.html)
