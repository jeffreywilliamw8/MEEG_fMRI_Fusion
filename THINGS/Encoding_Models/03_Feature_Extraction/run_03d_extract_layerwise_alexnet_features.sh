#!/bin/bash
#SBATCH --mail-user=jeffreykatab@zedat.fu-berlin.de 
#SBATCH --job-name=extract_layerwise_alexnet_features
#SBATCH --mail-type=end
#SBATCH --mem=30000
#SBATCH --time=2:00:00
#SBATCH --qos=standard
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

module add CUDA/12.4.0
PYTHON_SCRIPT="03d_Extract_Layerwise_AlexNet_Features.py"
cd /home/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/code/03_Feature_Extraction
source /home/jeffreykatab/anaconda3/etc/profile.d/conda.sh
conda activate myenv
python3 $PYTHON_SCRIPT
