#!/bin/bash
#SBATCH -J fully
#SBATCH -p A800
#SBATCH -o out/seed6/fullysupervised/fullysupervised-%j.out
#SBATCH -e out/seed6/fullysupervised/fullysupervised-%j.err
#SBATCH -n 12
#SBATCH --gres=gpu:a800:2
#SBATCH --mail-type=end
#SBATCH --mail-user=1810828@tongji.edu.cn
module load cuda/11.8
module load miniconda3/24.1.2
source activate lan-pytorch
python3 fullysupervised.py --c config/seed6/fullysupervised/fullysupervised.yaml