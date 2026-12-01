#!/bin/bash
#SBATCH --mail-user=jeffreykatab@zedat.fu-berlin.de
#SBATCH --job-name=dnn_rsa_alexnet
#SBATCH --mail-type=end
#SBATCH --mem=16000
#SBATCH --time=01:00:00
#SBATCH --qos=standard
#SBATCH --array=0-55

# Create the parameters combinations
# fMRI: 3 subjects x 8 layers = 24 jobs (indices 0-23)
# MEG:  4 subjects x 8 layers = 32 jobs (indices 24-55)
declare -a modality_all
declare -a subject_all
declare -a layer_all

layers=('conv1' 'conv2' 'conv3' 'conv4' 'conv5' 'fc6' 'fc7' 'fc8')

index=0
for s in $(seq 1 3) ; do
    for l in "${layers[@]}"; do
        modality_all[$index]='fmri'
        subject_all[$index]=$s
        layer_all[$index]=$l
        ((index=index+1))
    done
done
for s in $(seq 1 4) ; do
    for l in "${layers[@]}"; do
        modality_all[$index]='meg'
        subject_all[$index]=$s
        layer_all[$index]=$l
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID
modality=${modality_all[$SLURM_ARRAY_TASK_ID]}
subject=${subject_all[$SLURM_ARRAY_TASK_ID]}
layer=${layer_all[$SLURM_ARRAY_TASK_ID]}
echo modality: $modality
echo subject: $subject
echo layer: $layer

# Wait a bit so it doesn't crash
sleep 8

# Change to the .py script directory
cd /home/jeffreykatab/Projects/fusion/THINGS/RSA/code/06_DNN_RSA

# Activate the Anaconda environment
source /home/jeffreykatab/anaconda3/etc/profile.d/conda.sh
conda activate myenv

# Run the job
python 06a_DNN_RSA_AlexNet.py --modality $modality --subject $subject --layer $layer
