#!/bin/bash

#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --time=23:57:00
#SBATCH -o ./slurm-%j.out  # Write the log in $SCRATCH

python main.py --batch_size 64 --model distilgpt2 --method FASP --pruned_heads_ratio 0.2 --gamma 0.5 --targeted_holistic_bias gender_and_sex --prompting holistic --seed 1
