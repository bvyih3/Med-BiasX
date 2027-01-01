# Med-BiasX
PyTorch code for MICCAI 2025 paper "Med-BiasX: Robust Medical Visual Question Answering with Language Biases".  
  
# Requirements
* python 3.7.11
* pytorch 1.10.2+cu113
* torchvision 0.11.3+cu113

# Installation
```bash
conda create -n Med-BiasX python=3.7
conda activate Med-BiasX
pip install -r requirements.txt
```

## Data Setup
keep file in the folders set by `utils/config.py`.
More details please refer to [https://github.com/bvyih3/CEDO/data](https://github.com/bvyih3/CEDO/tree/main/data)

## Preprocessing

The preprocessing steps are as follows:

1. process questions and dump dictionary:
    ```
    python tools/create_dictionary.py
    ```

2. process answers and question types, and generate the frequency-based margins:
    ```
    python tools/compute_softscore.py
    ```
3. convert image features to h5:
    ```
    python tools/detection_features_converter.py 
    ```

## Model training instruction
```
    python main_arcface.py --name test-VQA --gpu 0 --dataset DATASET
   ```
Set `DATASET` to a specfic dataset such as `slake`, `slake-cp`, `vqa-rad`, and `vqa-rad-cp`. 

## Model evaluation instruction
```
    python main_arcface.py --name test-VQA --test
   ```

## Errata

- **Table 3 (SLAKE-BIAS):** The Open accuracy of the baseline should be **60.50%** instead of **64.80%**, consistent with the RMLVQA baseline in Table 1.

These corrections do not affect the overall accuracy rankings or the main conclusions of our paper. We apologize for any confusion caused.
