# Dacon | 데이터 분석·예측 대회 기록

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) [![검증](https://github.com/jinwon25/Dacon/actions/workflows/portfolio-ci.yml/badge.svg?branch=main)](https://github.com/jinwon25/Dacon/actions/workflows/portfolio-ci.yml)

모기 비행 궤적과 투구 성공 확률 등 예측 문제를 푼 대회 기록과, 데이터를 활용해 만든 웹서비스를 모았습니다.
각 프로젝트에 문제와 접근 방법, 실험 결과, 실패한 시도, 실행 절차를 기록했습니다.
작성자: [@jinwon25](https://github.com/jinwon25)

<a id="먼저-볼-프로젝트"></a>

## 전체 프로젝트

| 프로젝트 | 상태·결과 | 주요 접근 |
|---|---|---|
| [모기 비행 궤적 예측](모기%20비행%20궤적%20예측%20AI%20경진대회/README.md) | 종료 · 2위 / 543팀 · Private R-Hit@1cm **0.703151** ↑ | Kalman 잔차, Neural ODE, Frenet, 회전물리 앙상블. 오차 분석과 로컬·제출 성능 비교 |
| [투구 제구 성공 확률 예측](투구%20제구%20성공%20확률%20예측%20AI%20온라인%20해커톤/README.md) | 종료 · 5인 팀 리더보드 20위 / 1,090팀 · Public BSS **1182.9497** ↑ | 도메인 분리, 시간축 검증, 국소 보정. 본인은 EDA부터 최종 재현 패키지까지 전반 담당 |
| [스마트 창고 출고 지연 예측](스마트%20창고%20출고%20지연%20예측%20AI%20경진대회/README.md) | 종료 · 32위 / 607팀 · LB MAE **9.86576** ↓ | 분포 이동 분석, GBDT·CNN·GRU 19개 모델의 SLSQP 가중 앙상블 |
| [풍력발전량 예측 · BARAM 2026](제3회%20풍력발전량%20예측%20AI%20경진대회%20-%20BARAM%202026/README.md) | 종료 · 291위 / 985팀 · Public **0.6474704399** ↑ | 기상장·물리 특징, 그룹별 검증, 실패 분석 |
| [식음업장 메뉴 수요 예측](식음업장%20메뉴%20수요%20예측%20AI%20온라인%20해커톤/README.md) | 종료 · 352위 / 817팀 · Private 가중 SMAPE **0.5481** ↓ | 지표 특성 분석, 업장별 단순 통계 블렌드 |
| [K리그 최종 패스 좌표 예측](K리그-서울시립대%20공개%20AI%20경진대회/README.md) | 종료 대회 학습 · 로컬 CV 거리 **13.95** ↓ | **DuckDB SQL EDA**, GBDT·GRU, 관찰→가설→검증 |
| [내가 축구 감독이라면 · RE:TACTIC](내가%20축구%20감독이라면/README.md) | 전술 웹서비스 프로토타입 | 실제 관측·사용자 입력·휴리스틱 구분, React·TypeScript |
| [제주 AI Agent · 물어봅서](제주%20AI·빅데이터%20활용%20AI%20Agent%20개발%20챌린지/README.md) | 종료 · 개인 **107위** | 자연어 질문을 분석 조건으로 바꾸고 DuckDB로 집계해 결과와 근거 SQL을 제시 |

↑는 높을수록, ↓는 낮을수록 좋습니다. 점수는 대회 평가 데이터에서 측정했으며, 실제 운영 비용이나 서비스 효과는 측정하지 않았습니다. 대회 순위·참가 팀 수는 프로젝트 기록 기준이며, K리그 CV는 공식 리더보드 점수가 아닙니다. 투구의 리더보드 순위와 오프라인 본선 진출·수상은 별개입니다.

## 저장소를 읽는 방법

1. 프로젝트 README에서 **문제 → 접근 → 결과 → 한계**를 확인합니다.
2. 분석에 사용한 코드와 노트북은 `src/`, `sql/`, `notebooks/`에 있습니다.
3. `docs/`, `research/reports/`에는 어떤 실험을 했고 왜 그 방법을 골랐는지 기록했습니다. 과거 로그의 “현재”는 작성 당시를 뜻합니다.

## 공개 범위와 실행

코드, 실행 출력을 지운 노트북, 설명 문서와 집계한 실험 지표를 공개합니다.
대회 원본 데이터, 행별 예측·OOF, 선수 연결표, 학습 모델, 제출 ZIP, 비공개 공유 링크는 **커밋 이력에서도 제외**했습니다.
데이터는 각 대회의 공식 데이터 페이지에서 이용 조건에 따라 직접 받아야 합니다.

```bash
git clone https://github.com/jinwon25/Dacon.git
cd Dacon
python .github/scripts/audit_public_repository.py --history
python -m unittest discover -s .github/tests -v
```

위 검사는 Python 표준 라이브러리만 사용합니다. 모델을 학습하려면 프로젝트별 의존성을 설치하고 데이터를 준비해야 합니다.
투구 프로젝트에서 원래 제출물을 그대로 재조립하려면 비공개 체크포인트가 필요합니다. 공개 저장소만으로는 전체 점수 재현을 보장할 수 없습니다.

공개 판단·규정·검증 결과는 [공개 검토 기록](.github/PUBLICATION.md)에 모았습니다. `.github/scripts/`·`.github/tests/`는 공개 파일 검사를 위한 보조 도구이고, 분석 코드는 각 프로젝트 안에 있습니다.

## 함께 볼 분석 프로젝트

대회 솔루션 외에 의사결정과 해석 중심 사례는 [이커머스 고객 세분화](https://github.com/jinwon25/ecommerce-customer-segmentation), [KBO 투수 피로도](https://github.com/jinwon25/KBO-pitcher-fatigue), [취업 준비 텍스트 마이닝](https://github.com/jinwon25/employment-readiness-text-mining)에서 확인할 수 있습니다.
