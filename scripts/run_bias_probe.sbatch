#!/usr/bin/env bash
#SBATCH --job-name=biasprobe
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=00:40:00
#SBATCH --output=./biasprobe_%j.out
#SBATCH --error=./biasprobe_%j.err
set -euo pipefail
source ./setup_env.sh
cd .

echo "########## SHEAR ManyTimes 64^3, 25 consecutive timesteps ##########"
python scripts/error_bias_probe.py \
  --data ariadne/configs/data_3d_ieu_shear_manytimes.yaml \
  --config ariadne/configs/model_ae_phaedra_3d_16cubed_A.yaml \
  --checkpoint /path/to/home/ariadne/AE/Phaedra_16cubed_A/checkpoints/ariadne_16cubed_A_9750 \
  --members 56 57 58 59 --bands 1 2 4 8 16 32

echo "########## TAYLOR-GREEN 32^3, 51 consecutive timesteps ##########"
python scripts/error_bias_probe.py \
  --data ariadne/configs/data_3d_taylorgreen.yaml \
  --config ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml \
  --checkpoint /path/to/home/ariadne/AE/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_9750 \
  --members 9820 9821 9822 9823 --bands 2 4 8 16
