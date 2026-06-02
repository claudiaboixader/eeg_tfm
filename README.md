## Connection Steps

/dtu/3d-imaging-center/courses/conda/miniconda3/bin/python -m venv .tfm

1. Open a terminal:
bash
ssh s257386@login2.hpc.dtu.dk

# per connectar fora de la DTU
bash
ssh -i ~/.ssh/gbar s257386@login2.hpc.dtu.dk

voltash or a100sh


2. Start python environment
bash
cd directori environemnt tfm
source .\.tfm\bin\activate    


3. Start Jupyter
bash
# python -m ipykernel install --user --name=tfm --display-name "Python (tfm)"      

# force to use the required versions
module purge
module load cuda/12.3.2
module load cudnn/v8.9.7.29-prod-cuda-12.X
# chose gpu node ot use
export CUDA_VISIBLE_DEVICES=0
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/appl/cuda/12.3.2"
export LD_LIBRARY_PATH=/appl/cuda/12.3.2/lib64:$LD_LIBRARY_PATH

jupyter notebook --port=44002 --ip=$HOSTNAME --no-browser


4. On VSCode paste the HOSTNAME address with the token when selecting a kernel

# check quota usage
getquota_work3.sh

# load data to hcp
scp -r "C:\Users\Claudia Boixader\Desktop\eeg\data\raw\scalp\sub08_*.xdf" s257386@login2.hpc.dtu.dk:/work3/s257386/data/raw/scalp

scp -r "C:\Users\Claudia Boixader\Desktop\eeg\src\models\ieee_mi.ipynb" s257386@login2.hpc.dtu.dk:/zhome/54/2/228544/tfm/src/models/

# copy created datasets from hpc to tfm directory
scp -r s257386@login2.hpc.dtu.dk:/work3/s257386/data/dataset/sub02/eyes* "C:\Users\Claudia Boixader\Desktop\eeg\data\dataset\sub02" 

scp -r s257386@login2.hpc.dtu.dk:/zhome/54/2/228544/tfm/output/plots/results/* "C:\Users\Claudia Boixader\Desktop\eeg\output\plots\results" 
