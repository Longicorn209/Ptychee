# Ptychee

Authors:
- Zeyu Wang
- Xiaoyan Wu

A lightweight demonstration toolbox for 4D-STEM data analysis and reconstruction, developed in Python and PyTorch.

This repository contains a collection of reconstruction and visualization routines for 4D-STEM datasets, including ptychographic reconstruction and other diffraction-based imaging methods.

The code is provided as a compact demonstration package together with a sample dataset and several Jupyter notebook tutorials.

## Features

Current demonstration modules include:

- 4D-STEM data preprocessing
- Diffraction pattern rotation estimation
- Center-of-Mass (CoM) and integrated CoM (iCoM) analysis
- Virtual detector imaging
- Simple parallax reconstruction (acBF)
- Ptychographic reconstruction:<br>
    \* Analytical WDD and SSB methods<br>
    \* 3D linear inversion (LINV) method (https://arxiv.org/abs/2610.15303)<br>
    \* Iterative LSQML and ePIE methods, with probe aberration fitting, scan-position correction, and adaptive propagator updates

## Installation
```bash
git clone https://github.com/Longicorn209/Ptychee

cd Ptychee

pip install -r requirements.txt
```

## Tested Environments
- CUDA              12.4
- Apple MPS         Supported
- Python            3.11
- PyTorch           2.1.1
- NumPy             1.26.4
- Matplotlib        3.10.3
- Tifffile          2023.9.26
- Scikit-Image      0.22.0

## Quick Start

Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the Jupyter notebooks (`run_ptyChee_*.ipynb`) and execute the cells to explore the demonstration workflows.

## Dataset

A small example dataset is provided in the `data/` directory for demonstration and testing.

The dataset is stored in compressed `.zip` format due to high sparsity.

Before running the demo, please unzip the dataset.

## Citation

If you use this repository in academic work, please cite the following associated publications:

https://doi.org/10.1038/s41586-025-09693-6

https://doi.org/10.1021/jacs.5c03627

## Acknowledgements

The authors would like to thank Enci Zhang for their valuable assistance during the early stages of code development.

## License

GPL 3.0 License.
