# QE patches

| patch | base | status |
|---|---|---|
| 01-radialpart-tab.patch | QE 7.6 | **obsolete.** Superseded by QE MR !2966 (in develop). It reproduces 7.6's truncated radial integral (error 0.3-0.6 % for r=1, wrong for r=2,3; see ../README.md). |
| 02-mmn-gshift-reindex.patch | QE 7.6 | superseded by the develop version below |
| 02-mmn-gshift-reindex-develop.patch | QE develop fdfd371 | current. k+b G shift by re-indexing instead of two FFTs per band; Mmn identical to develop (1e-12) |
