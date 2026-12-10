#!/bin/bash -l
#SBATCH --ntasks=128
#SBATCH -J testSOAP
#SBATCH -o testSOAP.%j.out
#SBATCH -e testSOAP.%j.err
#SBATCH -p cosma8
#SBATCH -A dp004
#SBATCH -t 0:30:00

module purge
module load python/3.12.4 gnu_comp/14.1.0 openmpi/5.0.3 parallel_hdf5/1.12.3
source openmpi-5.0.3-hdf5-1.12.3-env/bin/activate

# Which simulation to do
sim="L0100N0752/Thermal"

# Snapshot number to do
snapnum=0127

python3 tests/COLIBRE/find_halo_ids_cosma.py $sim $snapnum

# File containing the halo indices to do, one index per line. The snapshot
# number is substituted into the filename.
halo_indices_file="tests/COLIBRE/halo_indices_{snap_nr:04d}.txt"

# Create parameters files
python tests/COLIBRE/create_parameters_file_cosma.py

# Remove tmp directory (so we don't load chunks if they already exist)
rm -r cosma_output/SOAP-tmp

# # Run SOAP on 128 cores processing the selected halos. Use 'python3 -m pdb' to start in the debugger.
mpirun -np $SLURM_NTASKS python SOAP/compute_halo_properties.py \
       ./tests/COLIBRE/test_parameters_cosma.yml \
       --halo-indices-file ${halo_indices_file} \
       --sim-name=${sim} --snap-nr=${snapnum} --chunks=1

