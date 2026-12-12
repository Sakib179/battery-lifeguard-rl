# XJTU deep learning benchmark

Run mode soh. SOH device mps. PBT device cpu. Seed 42.

## Current SOH

Selected model under the non-regression criteria is Notebook 24 CC–CV.

    model                      Adaptive CC–CV  Guarded Ridge  Notebook 24 CC–CV  Original CCT-Net  Selective state-space
    window     metric                                                                                                   
    Full curve MAE                      0.099          0.141              0.117             0.133                  0.099
               Maximum                  2.413          3.369              3.124            10.965                  2.277
               Worst 10% mean           0.372          0.549              0.424             0.590                  0.358
    Last 20    MAE                      0.136          0.189              0.147             0.180                  0.126
               Maximum                  2.282          2.365              2.274            10.965                  2.277
               Worst 10% mean           0.430          0.606              0.479             0.788                  0.432
    SOH ≤82%   MAE                      0.162          0.260              0.176             0.196                  0.159
               Maximum                  2.282          2.365              2.274             2.407                  2.277
               Worst 10% mean           0.376          0.559              0.429             0.518                  0.375

Main scores include all original labels. The replay used the same cohort retrospectively.
