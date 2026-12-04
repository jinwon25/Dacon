# v18 실행·배치 불변성 검사

원제에는 v16로 적혀 있지만 아래에서 실제로 검사한 후보는 v18입니다. [패키지 검증표 읽는 법](../../docs/README.md#패키지-검증표-읽는-법)

원제: v16 residual package validation

- Candidate / parent: `submit_v18.zip` / `submit_v15.zip`
- Representative runtime: **31.223s**, peak **1450.6MB**
- Batch max absolute difference: **1.110e-16**
- Domain comparison: `{'R_CORE': {'rows': 96, 'mean_difference': 0.0018756426424827854, 'mean_abs_difference': 0.004896523907406345, 'max_abs_difference': 0.015257234526876107}, 'R_ANCHOR': {'rows': 64, 'mean_difference': -8.673617379884035e-18, 'mean_abs_difference': 1.0408340855860843e-17, 'max_abs_difference': 1.1102230246251565e-16}, 'F': {'rows': 64, 'mean_difference': 0.0, 'mean_abs_difference': 0.0, 'max_abs_difference': 0.0}}`
- All gates: **True**
