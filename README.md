<p align="center">
  <img alt="ANKER" src="assets/anker-logo.svg" width="720">
</p>

<p align="center"><em>99.9% noise? Nah, I'd win.</em></p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3fb950.svg"></a>
  <a href="https://www.cosmos.esa.int/web/gaia/dr3"><img alt="Data: Gaia DR3" src="https://img.shields.io/badge/data-Gaia%20DR3-388bfd.svg"></a>
</p>

ANKER removes field stars from a stellar cluster candidate. You give it Gaia
astrometry of a region and a group of stars that contains a cluster, and it
tells you which of those stars belong to the cluster. There is nothing to tune:
the field is measured from the region itself, and the cluster is a single
Gaussian in parallax and proper motion fitted against that measurement.

## Installation

```
pip install -r requirements.txt
```

`anker.py` is a single file and only needs numpy, scipy and pandas, so you can
also just copy it into your own project. matplotlib and jupyter are for the
tutorial.

## Usage

```python
import pandas as pd
import anker

stars = pd.read_csv('ngc2451a.csv')
labels = anker.remove_noise(stars)      # 0 for cluster members, -1 for field
```

If the table is a whole region with several candidates, pass their labels
(-1 for stars in no candidate) as `anker.remove_noise(stars, labels=candidates)`.
`tutorial.ipynb` goes through the example step by step.

## Example data

`ngc2451a.csv` holds every Gaia DR3 star in a box around the open cluster
NGC 2451A, 1763 stars in all. The box is drawn in heliocentric Galactic X, Y, Z
(distance from 1/parallax) around the cluster's members in Hunt & Reffert
(2024) and reaches 7.5 per cent of their extent beyond them on each side. Only
stars with `parallax_over_error > 4.5` and `fidelity_v2 > 0.5` (Rybizki et al.
2022) are kept. The column `hr24_member` is 1 for the 407 stars that Hunt &
Reffert list as members, so the result can be compared with their catalogue.
The column `radial_velocity` is the Gaia DR3 radial velocity, which 525 of the
stars have. ANKER does not use it, so the tutorial uses it as an independent
check.

## Citing ANKER

If ANKER helps with published work, please cite it. The "Cite this
repository" button on GitHub gives the reference.

ANKER is released under the MIT license, see `LICENSE`.

## References

- Gaia Collaboration, Vallenari, A., et al. 2023, A&A, 674, A1
- Hunt, E. L. & Reffert, S. 2024, A&A, 686, A42
- Rybizki, J., et al. 2022, MNRAS, 510, 2597

## Acknowledgements

ANKER was written in my free time as a summer project and received no funding.

This work has made use of data from the European Space Agency (ESA) mission
Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing
and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has
been provided by national institutions, in particular the institutions
participating in the Gaia Multilateral Agreement.
