# XJTU deep learning benchmark

Run mode soh, CC–CV device mps, PBT device cpu, notebook seed 24.
Positive reduction means the deep model had lower error on paired rows.

## Current SOH

    model                      CC–CV observation  CC–CV with temporal update  Guarded CCT-Net and Ridge blend  Guarded Ridge  Original CCT-Net
    window     metric                                                                                                                         
    Full curve MAE                         0.117                       0.117                            0.122          0.141             0.133
               Maximum                     9.575                       3.124                            3.269          3.369            10.965
               Worst 10% mean              0.438                       0.424                            0.523          0.549             0.590
    Last 20    MAE                         0.161                       0.147                            0.161          0.189             0.180
               Maximum                     9.575                       2.274                            2.386          2.365            10.965
               Worst 10% mean              0.644                       0.479                            0.573          0.606             0.788
    SOH ≤82%   MAE                         0.173                       0.176                            0.211          0.260             0.196
               Maximum                     2.313                       2.274                            2.386          2.365             2.407
               Worst 10% mean              0.414                       0.429                            0.512          0.559             0.518

Stability and coverage details are available in the exported CSVs.
