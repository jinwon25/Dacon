# v19 실행·배치 불변성 검사

[패키지 검증표 읽는 법](../../docs/README.md#패키지-검증표-읽는-법)

원제: submit_v19 joint state/mode validation

- Candidate / parent: `submit_v19.zip` / `submit_v17.zip`
- Representative runtime: **58.051s**, peak **1423.1MB**
- Batch max absolute difference: **1.110e-16**
- Domain comparison: `{'R_CORE': {'rows': 128, 'mean_difference': -0.0015767410319497705, 'mean_abs_difference': 0.00775742189569502, 'max_abs_difference': 0.02217374323936272}, 'R_ANCHOR': {'rows': 128, 'mean_difference': 0.015537968895771765, 'mean_abs_difference': 0.015537968895771765, 'max_abs_difference': 0.0394460613166856}, 'F': {'rows': 128, 'mean_difference': -0.015609482272284581, 'mean_abs_difference': 0.01711689274625689, 'max_abs_difference': 0.0405696801113149}}`
- All gates: **True**
