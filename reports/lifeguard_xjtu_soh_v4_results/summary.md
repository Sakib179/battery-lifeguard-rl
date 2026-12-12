# XJTU deep learning benchmark

Run mode full. SOH device mps. PBT device cpu. Seed 42.

## Current SOH

Selected model under the non-regression criteria is Notebook 24 CC–CV.

    model                      Guarded Ridge  Notebook 24 CC–CV  Original CCT-Net  Refit adaptive CC–CV  Refit state-space  V3 State-Space  V4 causal fusion
    window     metric                                                                                                                                       
    First 10   MAE                     0.282              0.142             0.171                 0.221              0.129           0.198             0.140
               Maximum                 1.499              1.031             1.380                 1.596              0.757           1.954             0.764
               Worst 10% mean          0.887              0.555             0.680                 1.078              0.438           0.959             0.502
    Full curve MAE                     0.141              0.117             0.133                 0.102              0.085           0.099             0.087
               Maximum                 3.369              3.124            10.965                 2.321              2.284           2.277             2.295
               Worst 10% mean          0.549              0.424             0.590                 0.356              0.285           0.358             0.298
    Last 20    MAE                     0.189              0.147             0.180                 0.138              0.115           0.126             0.118
               Maximum                 2.365              2.274            10.965                 2.321              2.284           2.277             2.295
               Worst 10% mean          0.606              0.479             0.788                 0.463              0.401           0.432             0.410
    SOH ≤82%   MAE                     0.260              0.176             0.196                 0.169              0.144           0.159             0.147
               Maximum                 2.365              2.274             2.407                 2.321              2.284           2.277             2.295
               Worst 10% mean          0.559              0.429             0.518                 0.393              0.340           0.375             0.353

Main scores include all original labels. The replay used the same cohort retrospectively.

## Remaining useful life
PBT used four checkpoint-held-out XJTU cells. Notebook 11 additionally used the current charge.

     cycle     candidate     ML     DL  error_reduction_pct
        50    PBT frozen 14.382 23.433              -62.935
        50 PBT + adapter 14.382 22.297              -55.040
       100    PBT frozen 19.019 17.773                6.553
       100 PBT + adapter 19.019 13.870               27.071
