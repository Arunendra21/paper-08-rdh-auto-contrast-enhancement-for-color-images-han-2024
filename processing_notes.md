# Processing Notes — RDH Auto Contrast Enhancement for Color Images (Han 2024)

- **Paper:** Libo Han, Yanzhao Ren, Sha Tao, Xinfeng Zhang, Wanlin Gao, J. Vis. Commun. Image R., vol. 101, 2024
- **Reproduction tier:** A
- **Status:** Completed (full reproduction)

## What was reproduced
Per-channel reversible histogram-expansion CE on real RGB color images, with per-channel bit-exact reversibility verified.

## Reproduced vs reported
Reversible color contrast enhancement and the payload/fidelity trade-off are reproduced. The paper's exact color-space handling and automatic stopping are approximated (independent per-channel processing + iteration count), stated openly.

## Honesty note
All numbers from the included code on real color test images; 'reported' cells reflect the paper.
