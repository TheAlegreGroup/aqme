Using AQME to set up a PySCF calculation
========================================

QPREP generates Gaussian and ORCA input files. This example instead uses AQME's
geometry-reading utility in a standalone PySCF script, starting from the flat
cclib JSON files written by QCORR.

Install PySCF and the `DeepMind DM21 interface <https://github.com/google-deepmind/deepmind-research/tree/master/density_functional_approximation_dm21>`__
in an environment supported by those projects before running this example.
They are separate from AQME's standard dependencies.

.. code:: python

    # run a PySCF single-point calculation  
    # with the DeepMind 21 (DM21) functional
    # using json files as input geometries 
    
    import os
    from aqme.utils import cclib_atoms_coords
    import json
    import glob
    from pathlib import Path
    from pyscf import gto, dft
    import density_functional_approximation_dm21 as dm21
    
    # read json files
    initial_dir = os.getcwd()
    w_dir_main = os.getcwd()+'/QCORR_1/successful_QM_outputs/json_files'
    os.chdir(w_dir_main)
    json_files = glob.glob('*.json')
    
    # run the PySCF calculations
    for file in json_files:
        with open(file) as json_file:
            cclib_data = json.load(json_file)
    
        atom_types,cartesians = cclib_atoms_coords(cclib_data, -1)
    
        coord_input = ''
        for i,atom in enumerate(atom_types):
            if i != 0:
                coord_input += ' '
            coord_input += atom+' '
                
            for j,cart in enumerate(cartesians[i]):
                coord_input += str(cart)
                if j != 2:
                    coord_input += ' '
                else:
                    if i != len(atom_types)-1:
                        coord_input += ';'
        
        charge = cclib_data['charge']
        mult = cclib_data['mult']
        spin = mult-1
        basis = 'ccpvdz'
    
        # creates mol object for the calculations
        mol = gto.Mole()
        mol.atom = coord_input
        mol.basis = basis
        mol.charge = charge
        mol.spin = spin
        mol.output = f'./{file.split(".")[0]}.log'
        mol.verbose = 3
        mol.build()
    
        # runs the PySCF calculation
        if spin == 0:
            energy = dft.RKS(mol)
        else:
            energy = dft.UKS(mol)
        energy._numint = dm21.NeuralNumInt(dm21.Functional.DM21)
        energy.chkfile = f'{Path(file).stem}.chk'
        energy.conv_tol = 1E-6
        energy.conv_tol_grad = 1E-3
        energy.kernel()
        
        # print results in the LOG file specified in mol.output                       
        energy.dump_scf_summary()
        energy.analyze()
        energy.spin_square()
    
    os.chdir(initial_dir)
