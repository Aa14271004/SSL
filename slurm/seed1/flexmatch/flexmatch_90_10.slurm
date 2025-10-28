#!/bin/bash
#SBATCH -J flexmatch_90
#SBATCH -p A800
#SBATCH -o out/seed1/flexmatch/flexmatch_90-%j.out
#SBATCH -e out/seed1/flexmatch/flexmatch_90-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 flexmatch.py --c config/seed1/flexmatch/flexmatch_90_10.yaml