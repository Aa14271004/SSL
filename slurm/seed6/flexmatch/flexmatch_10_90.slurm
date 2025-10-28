#!/bin/bash
#SBATCH -J flexmatch_10
#SBATCH -p L40
#SBATCH -o out/seed6/flexmatch/flexmatch_10-%j.out
#SBATCH -e out/seed6/flexmatch/flexmatch_10-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 flexmatch.py --c config/seed6/flexmatch/flexmatch_10_90.yaml