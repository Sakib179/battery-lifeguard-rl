# Unseen-archive harness (frozen before any model result)
Archives (never referenced in notebooks/modules/reports): MATR (LFP, 88 eligible), ISU_ILCC (40-cell seeded subset, 21 eligible), NA-ion (sodium-ion, 28 eligible; chemistry mismatch for Li-trained models).
Screened out: CALB (cells released only to cycle 100 / discontinuous), RWTH (cycle-1 capacity < 0.8*nominal), see audit_screen_*.csv. UL_PUR (2 cells), ZN-coin (zinc) not used.
Convention = transfer40.series: continuous cycle numbers, level = max discharge Ah / nominal, eligible if first level<=0.8 at cycle>100; eol = that cycle; query issue t in arange(50,eol,10), only cycles < t visible, true_rul = eol - t.
Files: audit.csv, sha256.json (archives), manifest.csv (3 seeded reference cells/archive, seed 50050), queries.csv, cache/<cell>.csv (per-cycle soh,qc,vc,vd,tc,td).
Code: notebooks_dl/lifeguard_rul/unseen_50.py (`history(cell, issue)` enforces causality).
