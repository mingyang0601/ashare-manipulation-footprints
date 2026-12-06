# Data license

The **labels** in `data/labels/` and the **aggregate results** in `results/` and `report/figdata/` are released under the
[Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
Please cite the project (see `CITATION.cff`) when you use them.

- The labels are derived from administrative penalty decisions published by the China Securities Regulatory Commission
  and its regional bureaus. Each row links to its source decision. No personal names are included.
- A stock appearing in a decision does **not** imply wrongdoing by the listed company, which is usually not a party to the case.
- **Market data are not redistributed.** The pipeline downloads them from public quote services (via AKShare, Tencent,
  Sina and Eastmoney); their terms of use apply to anything you download. `report/figdata/case_603031.csv` contains a
  rebased price index and turnover for a single stock over six months, only to reproduce Figure 3.
- Code is under the MIT license (`LICENSE`).
