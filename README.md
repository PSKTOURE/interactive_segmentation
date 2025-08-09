# Interactive Segmentation

This repository provides tools and scripts for interactive image segmentation, including multilabel segmentation and visualization. It is designed for research and experimentation with segmentation algorithms.

## Directory Structure

- `multilabel.py` — Python script for multilabel segmentation.
- `seg.py` — Main segmentation script.
- `seg.ipynb` — Jupyter notebook for interactive segmentation experiments.
- `images/` — Contains sample images and their segmented versions.
    - `*_s.png` — Segmented images.
    - `*.png` — Original images.
- `papers/` — Reference papers related to segmentation algorithms.
    - `iccv01.pdf`, `pami04.pdf`, `wang2007.pdf`

## Getting Started

1. **Requirements**
   - Python 3.10
   - Recommended packages: numpy, matplotlib, opencv-python

2. **Usage**
   - Run `seg.py` or `multilabel.py` for segmentation tasks:
     ```fish
     python seg.py
     python multilabel.py
     ```
   - Open `seg.ipynb` in Jupyter Notebook for interactive experiments.

3. **Images**
   - Place your images in the `images/` folder. Segmented results will be saved with `_s.png` suffix.

## References

See the `papers/` directory for foundational papers on segmentation algorithms.

## License

This project is for research and educational purposes.
