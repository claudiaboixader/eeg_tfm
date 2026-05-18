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

jupyter notebook --port=44002 --ip=$HOSTNAME --no-browser


4. On VSCode paste the HOSTNAME address with the token when selecting a kernel

# check quota usage
getquota_work3.sh

# load data to hcp
scp -r "C:\Users\Claudia Boixader\Desktop\eeg\data\raw\scalp\sub01_tt_*.xdf" s257386@login.hpc.dtu.dk:/work3/s257386/data/raw/scalp

# copy created datasets from hpc to tfm directory
scp -r s257386@login.hpc.dtu.dk:/work3/s257386/data/dataset/sub01/eyes_*_tt_*.npz "C:\Users\Claudia Boixader\Desktop\eeg\data\dataset\sub01" 