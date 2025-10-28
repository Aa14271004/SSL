#!/bin/bash
#SBATCH -J mixmatch_25_75
#SBATCH -p L40
#SBATCH -o out/mixmatch/mixmatch_25-%j.out
#SBATCH -e out/mixmatch/mixmatch_25-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 mixmatch.py --c config/mixmatch/mixmatch_25_75.yaml