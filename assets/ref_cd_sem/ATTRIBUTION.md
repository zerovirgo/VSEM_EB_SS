# Reference CD-SEM Benchmark Images & Open-Access Attribution

All reference images in `assets/ref_cd_sem/` are cropped `256×256` grayscale benchmarks derived from open-access Creative Commons Attribution (`CC BY 4.0`) peer-reviewed semiconductor metrology publications, paired with our reverse-engineered non-ideal 3D specimen models (`src/vsem_eb_ss/geometry/cd_metrology_cases.py`):

1. **Case 07 — FEOL 4×4 Orthogonal Gate / Fin-Bar CD-SEM Benchmark**
   - `case07_feol_ref_layout.png`: Binary Manhattan GDS design layout (`4×4` alternating horizontal/vertical bars).
   - `case07_feol_ref_sem.png`: Real wafer CD-SEM micrograph showing line-end pull-back, capsule corner rounding, trapezoidal sidewall edge bloom, and LER/grain texture.
   - **Source**: J. Chien *et al.*, *Electronics* **14**(15), 2973 (2025), Figure 2 (License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `https://www.mdpi.com/2079-9292/14/15/2973`).

2. **Case 08 — BEOL Dual-Damascene Trench & Tip-to-Tip (`T2T`) CD-SEM Benchmark**
   - `case08_beol_ref_sem.png`: Foundry **Hitachi CD-SEM** micrograph (`Type-1 Original`) of BEOL damascene long trenches (with dog-bone / spoon-shaped bulbous rounded tips), confined short inner trenches (showing ARDE / RIE-lagged shallower etch contrast), and flanking vertical bus-slot trenches.
   - `case08_beol_ref_layout.png`: Reconstructed idealized Manhattan rectangular design layout corresponding to the 13 damascene trenches in `case08_beol_ref_sem.png` for side-by-side non-ideality comparison.
   - **Source**: *Electronics* **15**(4), 803 (2026), Figure 5 (`Type-1 Original`) (License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `https://www.mdpi.com/2079-9292/15/4/803`).

3. **3D Non-Ideal Trapezoidal Sidewall, Corner-Rounding & LER Monte Carlo Physics Reference**
   - C.G. Li, S.F. Mao, Y.B. Zou, Y.G. Li, P. Zhang, H.M. Li, and Z.J. Ding, *"Monte Carlo simulation of CD-SEM images for linewidth and critical dimension metrology"*, *Scanning* **35**(2):127–139 (2013), `doi:10.1002/sca.21042`.
