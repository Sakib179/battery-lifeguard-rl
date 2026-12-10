# XJTU deep learning benchmark

Run mode soh, CCT-Net device mps, PBT device cpu, notebook seed 24.
Positive reduction means the deep model had lower error on paired rows.

## Current SOH
Keep the saved charge-only Ridge under the joint error and coverage criteria.

Combined full-curve SOH comparison

            metric    ML     DL  error_reduction_pct
               MAE 0.141  0.133                5.792
    Worst 10% mean 0.549  0.590               -7.537
           Maximum 3.369 10.965             -225.448
