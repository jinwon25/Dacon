# 데이터 출처와 이용 조건

기본 분석에는 제주빅데이터센터가 제주데이터허브에 공개한 데이터를 사용합니다. 원본은 각 데이터의 상세 페이지에서 이용 조건을 확인한 뒤 직접 받습니다.

| ID | 데이터 | 처리 |
|---|---|---|
| 502 | [시간대별 카드 이용금액](https://jejudatahub.net/data/view/data/502) | 이용자 유형·연령대·시간대별 월간 금액 |
| 1049 | [방문 형태별 와이파이 이용자 수](https://jejudatahub.net/data/view/data/1049) | 방문 유형별 월간 이용자 수 |
| 495 | [메뉴별 외식업 매출액](https://jejudatahub.net/data/view/data/495) | 메뉴별 월간 매출 |
| 512 | [일별 시간대별 버스 승차 인원](https://jejudatahub.net/data/view/data/512) | 날짜·시간대·이용자 유형별 승차 인원 |
| 561 | [일별 버스 승차 인원](https://jejudatahub.net/data/view/data/561) | 노선·승하차 구분·이용자 유형별 월간 집계 |

`scripts/setup_data.py`는 공개 데이터와 메타데이터를 `data/raw/<ID>/`에 받고, 각 날짜와 단위를 정리해 `data/jeju.duckdb`를 생성합니다. 일별 데이터의 실제 시작일과 종료일도 기록해 일부 날짜만 포함된 월을 확인할 수 있게 합니다. 561번 데이터는 대회 중 일부 집계값 누락이 공지됐으므로 노선 내 변화 추이를 읽을 때도 주의가 필요합니다.

센터 CSV 자동 식별에는 외부 공개가 허용된 제주빅데이터센터 데이터 명세서 v13의 컬럼·설명·단위를 사용합니다. 테스트용 CSV는 `scripts/make_center_samples.py`가 공개 명세와 공식 게시판 답변을 바탕으로 합성합니다. 별도로 제공된 참가자용 데이터 목록과 예시 행은 외부 배포가 제한됩니다. [공식 대회 게시판](https://daker.ai/public/hackathons/jeju-ai-bigdata-agent-challenge?section=board)

규칙 해석기의 표현을 검토할 때는 [spider-ko](https://huggingface.co/datasets/huggingface-KREW/spider-ko)(CC BY-SA 4.0)를, 개발 중 범위 밖 질문 평가에는 [korean-service-query-gating-v1](https://huggingface.co/datasets/taeyun16/korean-service-query-gating-v1)(MIT)을 참고했습니다. 앱의 집계에는 제주데이터허브 데이터와 이용자가 가져온 CSV가 쓰입니다.

Qwen3.5-4B(Apache-2.0)는 Ollama에서 선택적으로 실행합니다. 모델이 만드는 분석 계획은 JSON Schema로 검증하고, SQL과 숫자 계산은 프로그램이 처리합니다. 제한 데이터가 포함된 세션은 기본 설정에서 외부 AI 전송을 차단합니다. [Prompt 목록](prompts.md) · [jsonschema 라이선스](licenses/jsonschema-MIT.txt)
