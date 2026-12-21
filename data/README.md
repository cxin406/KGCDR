# Data layout

The archive contains the processed data used by the supplied KGCDR scripts. The files are under `data/processed/dc-data/data4/` so that the repository distinguishes derived inputs from any future raw-data download.

| File | Description |
| --- | --- |
| `data_4.txt` | Tabular drug--cell response pairs and labels in the format consumed by the loader. |
| `data_4.npy` | NumPy binary version of `data_4.txt`, loaded preferentially for speed. |
| `data_4.csv` | Human-readable tabular version of the response data. |
| `kg-id-sub1.txt` | Integer-indexed knowledge-graph triples. |
| `kg-id-sub1.npy` | NumPy binary version of the knowledge-graph triples. |
| `ratings_final.txt` | Empty legacy placeholder retained from the supplied project; the active response input is `data4/data_4.*`. |
| `kg_final.txt` | Empty legacy placeholder retained from the supplied project; the active KG input is `data4/kg-id-sub1.*`. |
| `sub-未知dc.txt` | Auxiliary source file retained verbatim from the supplied project; its provenance and encoding should be documented before public release. |

The archive does not claim that these files are newly generated or independently validated. Before a public Zenodo/GitHub release, add dataset provenance, licenses, preprocessing parameters, and checksums for every released data file.
