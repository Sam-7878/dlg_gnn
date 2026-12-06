# TDS R325 작업보고서: 지도교수 리뷰 반영(재배열·재서술 + 크기 기전 진단)

- 작업일: 2026-12-06
- 입력: `TDS_R324_지도교수리뷰_검토_R325_작업지시서.md`, `background.md`, R324 원고(`papers/submission_324`)
- 상태: **REVIEW BUILD READY**. QA 38개 항목 모두 PASS. 재현 패키지 `replay.py`(167 arrays)와 `check_diagnostics.py`(7,200행, 9개 통제)도 PASS. DOI는 R324와 같이 자리표시로 남아 있다.

## 1. 산출물

| 구분 | 경로 |
|---|---|
| Applied Sciences 원고 | `projects/tds/submission/applsci/325/tds_325_applsci.pdf` (23쪽, R324와 같음) |
| Preprints 원고 | `projects/tds/submission/preprints/325/tds_325_preprints.pdf` (24쪽) |
| Supplement | `projects/tds/submission/{applsci,preprints}/325/tds_325_supplement.pdf` (9쪽, S1–S18) |
| 소스 ZIP | `tds_325_applsci_source.zip`, `tds_325_preprints_source.zip` |
| 한국어판 | `projects/tds/papers/submission_325/korean/tds_325_korean.pdf` (26쪽; 사본은 이 폴더) |
| 교수님 재검토용 변경 요약 | 이 폴더의 `R325_변경요약_교수님검토용.md` |
| Cover letter 초안 | `projects/tds/submission/applsci/325/cover_letter.md` |
| 원고 소스 | `projects/tds/papers/submission_325/{common,korean,venues}` (`submission_324`는 그대로 보존) |
| 스크립트 | `projects/tds/scripts/revision325/{build.py,qa.py,build_korean.py,kofont.lua,figure_size_gin.py,diagnostic_tables.py,size_probe.py}` |
| 진단 결과 | `projects/tds/results/325/` (protocol_freeze_325.json, protocol_amendment_325a.json, probe_gate*.json, size_by_class_split.csv, probe_size.csv, probe_label.csv, p1_1_summary.json) |
| 빌드 영수증·QA | `projects/tds/reports/325/{build_receipt.json,qa.json}` |

재빌드 순서: `build.py` → `build_korean.py` → `qa.py` (`.venv_cuda`). 그림 재생성은 `figure_size_gin.py`, 진단 표 재생성은 `diagnostic_tables.py`로 한다.

PDF 이름은 메모리 규칙(프로젝트_작업_판)에 따라 `tds_325_<판>.pdf`로 붙였다. 작업지시서의 작업보고서 경로(`325_prof_review/325_prof_review/`)는 실제로 없는 폴더라서, 작업지시서가 있는 `325_prof_review/`에 저장했다.

## 2. 항목별 처리

| 항목 | 처리 |
|---|---|
| P0-1 제목 | 권고안 A로 바꿨다. `\Title`, `\TitleCitation`(짧은 판), preprint `\title`, Supplement, cover letter, 한국어판 5곳에서 일치하는지 QA가 확인한다. **최종 결정은 교수님·저자 몫이다.** |
| P0-2 Abstract | 두괄식으로 다시 썼다. 201단어(작업지시서 기준 ≤220, MDPI 권장 약 200), 수치 7개. 관측 창에 따라 방향이 바뀐다는 문장은 D1 규칙이 충족되어 넣었다 |
| P0-3 서론 | 첫 단락에 두 발견을 썼다. RQ를 관측 시점, 그래프 크기, 평가 점검의 세 기둥에 맞추고, 기여 2에서 그림 2를 언급했다 |
| P0-4 Methods | 3.3 설계 1(H1)과 3.4 설계 2(H2)를 만들었다. 각 절은 근거, 설계, 예측, 검증할 Results 절 번호로 끝난다. Size readouts와 Count-only 단락은 3.4로 옮기고 진단 절에서는 지웠다 |
| P0-5 그림 | 새 그림 2(`fig_size_gin.pdf`)와 Results의 짝 그림(`readout_size.pdf`, 기존 readout_comparison을 대체)을 만들었다. 그림 1의 작업 흐름 3단계 문구도 크기 비교를 반영하도록 고쳤다 |
| P0-6 Results 1:1 | 4.1 H1 → 4.2 H2(7일) → 4.3 H2(아카이브) → 4.4 H2c → 4.5 강건성 → 4.6 탐지기 순서로 배열했다. 각 절의 첫 문장이 예측이다. 아카이브의 작은 이득(+0.027, −0.009)은 "예측하지 못했다, 사후에 살펴보았다"고 쓰고 탐침 결과로 설명했다. 관측 창 1/3/7/14일 민감도는 관측 시점 설계를 검증하는 결과이므로 4.1 끝으로 옮겼다 |
| P0-7 곁가지 이동 | 시간 GATv2 절제 실험(수식 포함)과 GRU 비교 모델 설명은 Supplement로 옮기고, 본문에는 한두 문장만 남겼다. MC dropout·deep ensemble 통계는 본문에서 빼고 Supplement 표 S4에만 둔다. 일반 대조군(LightGBM, IF, focal, chain prior)과 그 표는 4.5 강건성으로 옮겼다 |
| P0-8 논의·결론 | 논의 순서: H1 → H2 → **"관측 창이 크기의 의미를 정한다"(신설)** → 목록 앞부분의 단순 모델 → 탐지기. 결론은 "두 가지 단순한 조건"으로 시작하고 체크리스트 권고로 끝난다 |
| P0-9 빌드·QA | `revision325` 스크립트와 QA를 새로 만들었다. 본문의 모든 수치가 R324 원고·표나 R325 진단에서 나왔는지 확인한다(새 수치 0건). 단, 이미 있는 값으로 계산한 차이 +0.027과 −0.009는 예외로 허용했다 |
| P1-1 진단 | 아래 3절 |
| P1-2 용어표 | Retained/full-history counts, Readout, GIN-0/GIN-size/GIN-sum을 추가했다 |
| P1-3 Cover letter | 새 제목과 두 조건 중심으로 다시 썼다. DOI와 추천 심사자는 자리표시로 남겼다 |
| P2 영문 교정 | 미실시. 교수님 재검토 뒤 R326에서 한다 |

## 3. P1-1 크기 기전 진단(학습 없음)

- **사전 고정**: `results/325/protocol_freeze_325.json`(2026-12-06 00:15 UTC)에 모형, 시드, 임베딩 정의, D1–D3 판정 규칙, 입력 해시를 실행 전에 기록했다.
- **관문 수정(투명하게 기록)**: 1·2차 시도는 저장된 test AP/ROC-AUC를 1e-5 이내로 재현하라는 관문에서 멈췄다. 7일 GIN-0의 점수가 거의 일정해서 float32 잡음이 동점에 가까운 순위를 바꿨기 때문이다(최대 차이 4.6e-5). 컨트랙트별 확률을 직접 비교하니 10개 체크포인트 모두 저장값과 1.3e-6 이내로 일치했다. 그래서 탐침 결과를 하나도 보기 전에 관문만 "컨트랙트별 확률 차이 ≤1e-5"로 바꿨다(`protocol_amendment_325a.json`). 판정 규칙은 그대로 두었다. 시도 기록은 `probe_gate_attempt1/2.json`에 있다.
- **결과(판정 규칙대로)**

| 진단 | 아카이브 | 7일 |
|---|---|---|
| D1 전체 이력 노드 중앙값(test, 양성 대 기타) | 530 대 2,223 (양성이 작다) | 534 대 42 (양성이 크다) → 방향 반전 규칙 충족 |
| D2 크기 R²(train / val / test 중앙값) | 0.788 / 0.683 / 0.524 → "부분적" | 0.890 / −2.134 / −0.641 → 테스트에서 "복원 불가(H2a 쪽)" |
| D3 레이블 ROC-AUC, 탐침 대 헤드(test) | 0.834 대 0.912 | 0.695 대 0.517 → "전이 안 됨" 규칙 미발동 |

- **해석**: 7일 GIN-0은 학습 기간 안에서는 크기를 담지만, 그 대응이 시간을 넘어 이어지지 않는다. 판정 규칙상 "H2a 쪽"이지만, 학습 R²가 높으므로 순수한 정보 부재라기보다 H2a와 H2b의 중간이다. 원고에도 이렇게 썼다. 임베딩 자체에는 전이되는 레이블 신호가 있는데 헤드가 이를 쓰지 못한다. 아카이브 GIN은 크기를 부분적으로 읽을 수 있어 명시적 크기의 이득이 작다. 이는 작업지시서 1-B의 통합 메시지를 뒷받침한다.
- **작업지시서 1-C와 다른 점**: 1-C는 split을 합친 값(238.5 대 649, 199 대 13)을 썼지만, 원고에는 test split 값을 썼다. 또 아카이브 **train split에서는 전체 이력 크기가 클래스를 구분하지 못한다**(ROC-AUC 0.497). 이 점을 원고(4.4)와 Supplement에 밝혔다.

## 4. 검수 체크리스트(작업지시서 8장)

- [x] 제목에 두 발견과 "Anomaly Detection"이 들어 있다
- [x] Abstract 201단어, 수치 7개, 두 조건이 각각 한 문장으로 나온다
- [x] 서론 첫 단락에 두 발견이 있다
- [x] Methods의 H1/H2 절이 예측 문장과 Results 절 참조로 끝난다
- [x] Results 4.1–4.4가 H1, H2(2a–2c)와 1:1로 대응하고, 첫 문장이 예측이다
- [x] 아카이브의 작은 이득을 P1-1 데이터와 함께 사후 해석으로 표시했다
- [x] 그림 2와 Results 짝 그림이 있다
- [x] 크기 분량: 실측 49.8%. 2026-12-06 저자 결정으로 현재 비율을 유지한다(40% 목표는 철회)
- [x] 본문 수치 변경 0건, replay/check_diagnostics PASS
- [x] applsci 본문 23쪽. 쪽수 기준은 2026-12-06 저자 결정으로 약 30쪽까지 허용(MDPI는 분량 제한 없음). 영문·한국어판 구조 일치(22개 블록 동일)
- [x] 사전·사후 구분 규칙(1-E)을 지켰다. 크기 비교가 첫 7일 패널을 본 뒤 계획되었다는 사실을 3.4절과 한계 절에 밝혔다

## 5. 남은 일

1. 교수님 재검토(한국어판 + 변경 요약). 제목 A안, 분량 비율, Supplement 이동에 대한 판단을 받는다.
2. R326: 재검토 반영, 영문 교정. 원고를 고치면 `build.py`의 `SOURCE_DATE_EPOCH`를 그날로 바꾼다.
3. 저자 단계(R324에서 이월): 서면 승인, score 라이선스, 공개용 permutation 패키지, Zenodo DOI → `--final` 빌드 → Preprints → MDPI(마감 2027-06-20).
4. commit/push는 하지 않았다.

## 6. 저자 결정 (2026-12-06)

- **제목**: A안으로 확정했다. 이미 다섯 곳 모두에 반영되어 있다.
- **분량**: MDPI는 분량 제한이 없으므로 본문은 약 30쪽까지 허용한다. 넘치는 내용은 Supplement로 옮긴다. QA 쪽수 기준을 23쪽에서 30쪽으로 바꿨다(`scripts/revision325/qa.py`).
- **크기 분량 비율**: 현재 약 5:5를 유지한다. QA 범위는 30–60%로 바꿨으며, 두 설계 중 한쪽이 사라지는 경우만 막는다.
- **Supplement 이동**: 필요하면 옮긴다. R325에서 옮긴 항목(시간 GATv2, GRU, MC dropout 통계)은 그대로 둔다.
- 재실행한 QA는 38개 항목 모두 PASS이다.
