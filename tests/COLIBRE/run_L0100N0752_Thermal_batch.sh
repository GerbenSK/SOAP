#!/bin/bash
#
# This runs SOAP on a few halos in the L0025N0376/Thermal_fiducial
# box on Cosma8. It can be used as a quick test of new halo property
# code. Takes ~2 minutes to run.
#
# Should be run from the SOAP source directory. E.g.:
#
# cd SOAP
# ./tests/FLAMINGO/run_L0025N0376_Thermal_fiducial.sh
#

# module purge
# module load python/3.12.4 gnu_comp/14.1.0 openmpi/5.0.3 parallel_hdf5/1.12.3
# source openmpi-5.0.3-hdf5-1.12.3-env/bin/activate

# Which simulation to do
sim="L0100N0752/Thermal"

# Snapshot number to do
snapnum=0127

# File containing the halo indices to do, one index per line. The snapshot
# number is substituted into the filename.
halo_indices_file="tests/COLIBRE/halo_indices_{snap_nr:04d}.txt"

properties_file="SOAP/particle_selection/SO_properties.py"

# Create parameters files
python tests/COLIBRE/create_parameters_file.py

num_radial_bins=60

for num_ang_bins in 12 48 108 192; do

       echo "=========================================="
       echo "Running SOAP:"
       echo "Radial bins: $num_radial_bins"
       echo "Angular bins: $num_ang_bins"
       echo "=========================================="

       # Update the bin parameters in SO_properties.py
       sed -i \
       -e "s/number_radial_bins=.*/number_radial_bins=${num_radial_bins},/" \
       -e "s/number_angular_bins=.*/number_angular_bins=${num_ang_bins},/" \
       "$properties_file"

       # Remove tmp directory
       rm -rf test_output/SOAP-tmp

       # Run SOAP
       mpirun -np 32 python SOAP/compute_halo_properties.py \
       ./tests/COLIBRE/test_parameters.yml \
       --halo-indices-file "${halo_indices_file}" \
       --sim-name="${sim}" \
       --snap-nr="${snapnum}" \
       --chunks=1

       # Rename output file to include bin numbers
       mv test_output/convergence/halo_properties_${snapnum}.hdf5 \
       test_output/convergence/halo_properties_${snapnum}_${num_radial_bins}_${num_ang_bins}.hdf5

done