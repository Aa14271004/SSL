#!/bin/bash
#SBATCH -J fixmatch_50
#SBATCH -p A800
#SBATCH -o out/seed4/fixmatch/fixmatch_50-%j.out
#SBATCH -e out/seed4/fixmatch/fixmatch_50-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 fixmatch.py --c config/seed4/fixmatch/fixmatch_50_50.yaml