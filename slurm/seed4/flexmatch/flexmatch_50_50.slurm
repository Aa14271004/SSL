#!/bin/bash
#SBATCH -J flexmatch_50
#SBATCH -p L40
#SBATCH -o out/seed4/flexmatch/flexmatch_50-%j.out
#SBATCH -e out/seed4/flexmatch/flexmatch_50-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 flexmatch.py --c config/seed4/flexmatch/flexmatch_50_50.yaml