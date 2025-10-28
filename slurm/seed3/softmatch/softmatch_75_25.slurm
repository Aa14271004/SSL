#!/bin/bash
#SBATCH -J softmatch_75
#SBATCH -p L40
#SBATCH -o out/seed3/softmatch/softmatch_75-%j.out
#SBATCH -e out/seed3/softmatch/softmatch_75-%j.err
#SBATCH -n 14
#SBATCH --gres=gpu:l40:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 softmatch.py --c config/seed3/softmatch/softmatch_75_25.yaml