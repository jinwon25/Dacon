# v15 실행·배치 불변성 검사

원제에는 v14로 적혀 있지만 아래에서 실제로 검사한 후보는 v15입니다. [패키지 검증표 읽는 법](../../docs/README.md#패키지-검증표-읽는-법)

원제: v14 refinement package validation

- Candidate / parent: `submit_v15.zip` / `submit_v13_fixed.zip`
- Representative runtime: **30.545s**, peak **1406.5MB**
- Batch max absolute difference: **1.110e-16**
- Domain comparison: `{'R_CORE': {'rows': 64, 'mean_difference': 6.938893903907228e-18, 'mean_abs_difference': 1.3877787807814457e-17, 'max_abs_difference': 1.1102230246251565e-16}, 'R_ANCHOR': {'rows': 64, 'mean_difference': 0.008367442067227913, 'mean_abs_difference': 0.008367442067227913, 'max_abs_difference': 0.020736804888373095}, 'F': {'rows': 64, 'mean_difference': -0.005485085365034723, 'mean_abs_difference': 0.00592995825630395, 'max_abs_difference': 0.0158841984448021}}`
- All gates: **True**
