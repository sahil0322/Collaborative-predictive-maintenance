# Dataset provenance

The experiments use FD001 and FD002 from the Turbofan Engine Degradation Simulation Data Set (C-MAPSS), supplied by NASA Ames Prognostics Center of Excellence (PCoE).

- **Dataset citation:** Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
- **NASA source:** [PCoE data repository, dataset 6](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/).
- **Matching archive:** [PCoE Turbofan Engine Degradation Simulation, version 2, Zenodo](https://doi.org/10.5281/zenodo.15346912), published by NASA Diagnostics and Prognostics Group. The record lists [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
- **Download:** [CMAPSSData.zip](https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1). The original download URL and date of the project's copy are unknown. The archive's MD5 was verified on Windows and matches the Zenodo record exactly.
- **Related paper:** Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. [DOI: 10.1109/PHM.2008.4711414](https://doi.org/10.1109/PHM.2008.4711414).

Raw data and the archive (including the accompanying article PDF) are excluded from Git. The experiments alter the original data by grouping engines into simulated sites, selecting training subsets, normalizing sensors, deriving causal features and RUL targets, and producing predictions, tables and visualizations. NASA-derived data are credited under the source archive's CC BY 4.0 terms. See [results notice](../results/NOTICE.md). NASA's data provision does not imply endorsement of this project.

## Archive verification

MD5 of the supplied archive and matching Zenodo record: `79a22f36e80606c69d0e9e4da5bb2b7a`.

SHA-256 of supplied archive: `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`

```text
e7aaef80c177333f400a4c1099fe76e67d244569b9397c937ec4cd3ed5b44a27  Damage Propagation Modeling.pdf
4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b  readme.txt
a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca  RUL_FD001.txt
c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b  RUL_FD002.txt
df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb  RUL_FD003.txt
196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1  RUL_FD004.txt
3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851  test_FD001.txt
de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02  test_FD002.txt
299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790  test_FD003.txt
1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5  test_FD004.txt
963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8  train_FD001.txt
dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f  train_FD002.txt
2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2  train_FD003.txt
27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218  train_FD004.txt
```
