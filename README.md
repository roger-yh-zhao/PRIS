

===


<img src="https://github.com/user-attachments/assets/89dde754-fca6-4f68-bafa-a2a3d627fb45" width="500px">

The code is avaiable at <https://github.com/roger-yh-zhao/PRIS>.

The demo is avaiable at [https://github.com/roger-yh-zhao/PRIS/test](https://github.com/roger-yh-zhao/PRIS/tree/main/test).

## **1.System requirements**

1.1 Python Dependencies are listed in requirements.txt.

1.2 This package is supported for Linux. The package has been tested on the following systems: Ubuntu 22.04.

1.3 No non-standard hardware is required.

## **2.Installation guide**

2.1 Instructions.

########################################################################

## Build environment

```
# pri.tar.gz is available at https://doi.org/10.5281/zenodo.22651663
mv pri.tar.gz yourpath/anaconda3/envs/pri/pri.tar.gz  
cd yourpath/anaconda3/envs/pri
tar -xzvf pri.tar.gz
conda activate pri
```

## Installation

```
#PRIS-main.zip is available at <https://github.com/roger-yh-zhao/PRIS>.
mv PRIS-main.zip yourpath/PRIS-main.zip
unzip PRIS-main.zip
```

########################################################################

2.2 Build environment and Installation typically takes less than 5 minutes.

## **3.DEMO**

3.1 Instructions to run on data.

########################################################################

## Example

Convert pdb structure to graph:

```
cd yourpath/PRIS-main/test
python pdb2graph.py
```

Output the pwm:

```
python test_model.py -m weight_MS2.pth -featsl 27 -e gps -gps_local ASGAT -gps_global SparseAttention
```

Convert pwm to score:

```
python pwm2score.py
```

Calculate metrics:

```
python metric.py
```

########################################################################

3.2 Expected output is avaiable at [https://github.com/roger-yh-zhao/PRIS/test/result](https://github.com/roger-yh-zhao/PRIS/tree/main/test/result).

3.3 The demo typically takes less than 5 minutes to run. The "Output the pwm" step typically takes less than 1 minute to run.

## **4.**&#x49;nstructions for use

Install ESM3:

```
conda create -n esm3 python=3.12 -y
conda activate esm3
pip install esm huggingface_hub httpx
hf download biohub/esm3-sm-open-v1 --local-dir .
```

Extract ESM3 embeddings:

```
#preper xxx.pdb and esmxxx.seq
mv xxx.pdb yourpath/PRIS-main/test/xxx.pdb
mv esmxxx.seq yourpath/PRIS-main/test/esmxxx.seq

cd yourpath/PRIS-main/test
python seq2esm.py -input xxx -weights yourpath/esm3_sm_open_v1.pth
```

Convert pdb structure to graph:

```
conda activate pri
python pdb2graph.py -input xxx
```

Output the pwm:

```
python test_model.py -m weight_MS2.pth -featsl 27 -e gps -gps_local ASGAT -gps_global SparseAttention -input xxx
```




Build environment
-------
````
# pri.tar.gz is available at https://doi.org/10.5281/zenodo.22651663
mv pri.tar.gz yourpath/anaconda3/envs/pri/pri.tar.gz  
cd yourpath/anaconda3/envs/pri
tar -xzvf pri.tar.gz
conda activate pri
````

Example
-------

Convert pdb structure to graph:
````
python pdb2graph.py
````

Output the pwm:
````
python test_model.py -m weight_MS2.pth -featsl 27 -e gps -gps_local ASGAT -gps_global SparseAttention
````

Convert pwm to score:
````
python pwm2score.py
````

Calculate metrics:
````
python metric.py
````
