#!/bin/bash
#SBATCH --mail-user=jeffreykatab@zedat.fu-berlin.de
#SBATCH --job-name=dnn_rsa_vdnn_llm
#SBATCH --mail-type=end
#SBATCH --mem=16000
#SBATCH --time=01:00:00
#SBATCH --qos=standard
#SBATCH --array=0-13

# Create the parameters combinations
# fMRI: 3 subjects x 2 DNNs = 6 jobs (indices 0-5)
# MEG:  4 subjects x 2 DNNs = 8 jobs (indices 6-13)
declare -a modality_all
declare -a subject_all
declare -a dnn_type_all

index=0
for s in $(seq 1 3) ; do
    for d in 'vdnn' 'llm'; do
        modality_all[$index]='fmri'
        subject_all[$index]=$s
        dnn_type_all[$index]=$d
        ((index=index+1))
    done
done
for s in $(seq 1 4) ; do
    for d in 'vdnn' 'llm'; do
        modality_all[$index]='meg'
        subject_all[$index]=$s
        dnn_type_all[$index]=$d
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID
modality=${modality_all[$SLURM_ARRAY_TASK_ID]}
subject=${subject_all[$SLURM_ARRAY_TASK_ID]}
dnn_type=${dnn_type_all[$SLURM_ARRAY_TASK_ID]}
echo modality: $modality
echo subject: $subject
echo dnn_type: $dnn_type

# Wait a bit so it doesn't crash
sleep 8

# Change to the .py script directory
cd /home/jeffreykatab/Projects/fusion/THINGS/RSA/code/06_DNN_RSA

# Activate the Anaconda environment
source /home/jeffreykatab/anaconda3/etc/profile.d/conda.sh
conda activate myenv

# Run the job
python 06d_DNN_RSA_VDNN_LLM.py --modality $modality --subject $subject --dnn_type $dnn_type
