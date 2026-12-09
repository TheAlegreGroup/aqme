#!/usr/bin/env python

###########################################################################################.
###########################################################################################
###                                                                                     ###
###  AQME is a tool that allows to carry out automated:                                 ###
###  (CSEARCH) Conformational searches and creation of COM files using RDKit and CREST  ###
###  (CMIN) Geometry refinement of initial conformers with xTB and ANI                  ###
###  (QCORR) Out put file processing from QM calculations and automated issue fixing,   ###
###  including imaginary freqs, spin contamination, isomerization issues and            ###
###  error terminations, among others                                                   ###
###  (QPREP) Use QM outputs, XYZ, SDF, PDB, JSON and other 3D formats to create input   ###
###  files for multiple QM programs                                                     ###
###  (QDESCP) Generate xTB molecular descriptors, including Boltzmann averaged values,  ###
###  to use in machine learning models                                                  ###
###                                                                                     ###
###########################################################################################
###                                                                                     ###
###  Authors: Juan V. Alegre Requena, Shree Sowndarya S. V., Brenda Manzanilla          ###
###                                                                                     ###
###  Please, report any bugs or suggestions to:                                         ###
###  jv.alegre@csic.es                                                                  ###
###                                                                                     ###
###########################################################################################
###########################################################################################.

from aqme.csearch import csearch
from aqme.cmin import cmin
from aqme.qprep import qprep
from aqme.utils import command_line_args
from aqme.qcorr import qcorr
from aqme.qdescp import qdescp
import subprocess
import sys


def main():
    """
    Main function of AQME, acts as the starting point when the program is run through a terminal
    """

    # load user-defined arguments from command line
    args = command_line_args()
    args.command_line = True

    if not args.csearch and not args.cmin and not args.qprep and not args.qcorr and not args.qdescp:
        print('x  No module was specified in the command line! (i.e. --csearch for conformer generation). If you did specify a module, check that you are using quotation marks when using options (i.e. --files "*.sdf").\n')
        sys.exit(1)

    failed = False
    for selected, module in [(args.csearch, csearch), (args.cmin, cmin),
                             (args.qprep, qprep), (args.qcorr, qcorr), (args.qdescp, qdescp)]:
        if not selected:
            continue
        try:
            result = module(**vars(args))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"\nx  AQME execution failed: {exc}")
            sys.exit(1)
        failed = failed or not getattr(result, "success", True)
    if failed:
        sys.exit(1)

if __name__ == "__main__":
    main()
