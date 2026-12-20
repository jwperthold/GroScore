#!/bin/bash
#SBATCH -J GroScoreFE
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --time=72:00:00
#SBATCH --nodes=2
#SBATCH --gres=gpu:2
#SBATCH --exclusive

# GROSCORE-FE ON FOUR A40s: one structure's whole workflow (setup, then every
# repeat's preparation and legs) in one allocation of two whole zen2_0256_a40x2
# nodes, 2 x A40, 16 cores / 32 CPUs and 250 GB each:
#     python groscore_fe.py --slurm vsc5_fe_a40x4
# A template that names --nodes sizes the allocation of a structure's whole workflow,
# so groscore_fe.py submits one job per structure with it (as --sequential does)
# rather than a chain of setup, preparation and leg jobs, each of which would hold
# all of it.
#
# What runs where (job_fe.run): stage 0 on the first node; the five probe replicas
# one per GPU (the fifth shares a GPU of the first node), each pinned to four cores
# next to its GPU, those on the second node as srun steps there; then
# utils/fe_pack.py runs the preparation (eight cores, one thread on each) and every
# ladder side by side, each rank on two cores of one L3 cache next to its GPU, at
# most four ranks per A40 (measured on VSC-5's A40 nodes, see fe_pack.py's header),
# so four A40s hold 16 ranks and one repeat's 66 to 92 states run in rounds, a
# ladder starting as soon as it fits. Estimated for one repeat (a simulation of the
# schedule on the throughputs measured on these nodes, 2026-12-20): the setup about
# 4.5 h (its five 20 ns probe replicas), then 28 to 36 h by the size of the bound
# ladder (6 to 32 states). Few node-hours per structure; three nodes
# (vsc5_fe_a40x6.sh) take fewer for a small bound ladder, and for a result within a
# day, vsc5_fe_a40x12.sh.
#
# GROMACS: the build with pull-coordN-initB (gitlab.com/jwperthold/gromacs
# 6bec5a46ce0f) in /gpfs/data/fs72111/perthold/software/gromacs-2027-initB, gmx
# (thread-MPI) and gmx_mpi (OpenMPI 4.1.5, UCX over InfiniBand), built by
# /gpfs/data/fs72111/perthold/software/build_gromacs_initB.sh. GROSCORE_GMXRC makes
# the job source its GMXRC, so the stock GROMACS ~/.bashrc puts on PATH is not used;
# both binaries carry RPATHs to gcc 12.2, CUDA 12.3 and OpenMPI, so no module load.
# SLURM_MPI_TYPE=pmi2: srun's default MPI plugin on VSC-5 is none, which starts every
# rank of gmx_mpi alone; --mpi=pmix crashed in PMIx's shmem store (VSC-5,
# 2026-12-19). All of it as one directive rather than export lines: groscore_fe.py
# appends #SBATCH lines after this template, and sbatch ignores every one that
# follows a command.
#SBATCH --export=ALL,GROSCORE_GMXRC=/gpfs/data/fs72111/perthold/software/gromacs-2027-initB/bin/GMXRC.bash,GROSCORE_GMX_MPI=gmx_mpi,SLURM_MPI_TYPE=pmi2

# SLOW NODES, EXCLUDED: the list of slurm/vsc5.sh (measured at 2.6x slower than the
# rest of the a40x2 pool over test13/14/15). It matters more here than there: a
# ladder spread over two nodes moves at the pace of its slowest rank. Regenerate it
# with python3 utils/fe_node_report.py <runs> --exclude-line.
#SBATCH --exclude=n3066-002,n3066-007,n3066-008,n3066-010,n3066-011,n3066-012
