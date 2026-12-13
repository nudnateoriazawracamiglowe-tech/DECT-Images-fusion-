# Fusion of Tomographic Images Acquired at Different Radiation Energy Levels

This repository contains the code developed for my Biomedical Engineering bachelor's thesis at the Silesian University of Technology.

## Project Overview

The project focuses on the fusion of tomographic images acquired at different X-ray tube voltage settings (kVp).

The experimental dataset consists of micro-CT images of a pig leg acquired at:

- **60 kVp**
- **90 kVp**

The objective is to investigate image fusion methods and evaluate their ability to combine information from both acquisitions.

## Dataset

The dataset consists of TIFF image slices of a pig leg organized into separate directories according to the acquisition energy.

The original image data are not included in this repository due to their size. Images aquired by myself for the thesis specifically 

## Repository Structure

- `fusion.py` – Python script for image loading and processing.
- `norm_params.json` – Stored normalization parameters.
- `.gitignore` – Specifies files and directories excluded from version control.

## Technologies

- Python
- NumPy
- TIFF image processing
- SimpleITK

## Project Status

Work in progress. Image loading, data handling and geometry verification are currently being developed. Further work will focus on image registration, fusion and quantitative evaluation.

## Author

Biomedical Engineering student  
Silesian University of Technology
