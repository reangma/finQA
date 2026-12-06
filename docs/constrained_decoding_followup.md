# 후속 탐색 실험(v2): XGrammar 제약 디코딩 (`v1-strict-schema`) 설계·검증·실행 가이드

이 문서는 D12 동결 본실험(v1, `reports/main_experiment/`, 1,380건) 이후 팀 합의로 진행하는 **구조화 출력 안정화 후속 실험(v2)**의 배경, 스펙, dev 40문항 사전 검증 결과, 평가셋 v2 실행 및 병합 매뉴얼을 정리한다.

---

## 1. 실험 위치와 보고 원칙

- **공식 본실험(v1)은 절대 교체하지 않는다.** v1(`exp-freeze-v1`, 커밋 `3a3e6c7`)이 공식 본실험 결과이며, v2는 보고서에 v1과 나란히 싣는 **구조화 출력 안정화 후속 탐색 실험**으로 구분한다.
- **도입 배경과 시간 순서를 투명하게 기록한다.**
  - 2026-12-05 dev 드라이런에서 `P1+A`·`M`의 JSON/스키마 형식 실패를 확인했고, 같은 날 [discussions.md](./discussions.md)의 **Q12**에서 공통 엔진 제약 디코딩 도입을 사전 검토했다.
  - 2026-12-06 본실험(v1) 결과 분석에서 `P1+A` failed 26건 중 16건(JSON 12, 스키마 4), `M` failed 33건 중 21건(1차 JSON 12, repair JSON 5, 스키마 4), `P1+B` repair 출력 실패 6건이 전략 효과를 가림을 확인했다(`P1+A`·`M`의 JSON 실패는 768토큰 잘림 0건).
  - 평가셋 문항 내용을 보고 수정한 것이 아니라 문항과 무관한 공통 형식 장치이지만, 평가셋 v1 집계 수치를 확인한 이후 진행한 탐색적 후속 실험임을 보고서에 명시한다.
- **실행 순서:** ① dev 40문항 사전 검증(완료) → ② 교수님 사전 확인 → ③ 평가셋 v2를 dev 확정 커밋(`2b4699e`) 그대로 **딱 1회만** 실행.

---

## 2. 팀 합의 스펙 (`2b4699e`, `v1-strict-schema`)

### 2-1. v1 동결본과 동일 유지 항목
- **데이터·채점:** 평가셋 92문항(`data_processed/eval_questions.jsonl`, `manifest.json`), 채점기(D04) 변경 없음.
- **모델·생성 정책:** `Qwen/Qwen2.5-7B-Instruct` 4-bit nf4, 모델·토크나이저 SHA `a09a35458c702b33eeacc393d103063234e8bc28`, `do_sample=False`, `max_new_tokens=768`, `MAX_LLM_CALLS=8`, `MAX_TOOL_CALLS=8`.
- **실행·측정 정책:** Colab Tesla T4, `order='random'`, `seed=42`, `warmup_calls=1`, `cache_policy='gc_cuda'`, `synchronize=True`, D10 패키지 6종 + `langgraph==1.2.25`, `langchain-core==1.9.0`. (`xgrammar==0.2.9`만 추가)
- **프롬프트·도구·검증기:** PR #18·#19·#20(4-1–4-5, D07) 포함 v1 동결본 그대로 유지.

### 2-2. 제약 스키마 범위 (`v1-strict-schema`)
- **원칙:** v1 `agents/schemas.py` 및 `agents/actions.py`의 Pydantic 검증 계약과 1:1로 일치하는 구조만 생성 시점에 강제한다([agents/constrained_decoding.py](../agents/constrained_decoding.py)).
  - `CalculationStep`: `operator`는 영문자 식별자 패턴(`^[A-Za-z][A-Za-z0-9_]*$`), `operands`는 `minItems: 1`. `execute_plan`의 13개 허용 연산자 enum이나 이항(2)/단항(1) arity 제약은 넣지 않아, 실행 단계 오류(`plan_execution_failed`)와 전략 B 수리 경계를 v1과 동일하게 유지한다.
  - `ToolAction.arguments`: `search_evidence`/`read_evidence`/`execute_plan`/`check_inputs` 도구별 discriminated union으로 전개.
  - Pydantic 교차 제약: `ReadArgs.one_mode`, `CheckArgs.check_mode`, `AgentResult.answer_matches_status` 반영. 상태 의존 검증(`preceding_results_only`)은 기존 사후 검증기에 유지.
- **Repair 호출 대상별 스키마 1:1 매핑:**

| 조건 / 호출 지점 | 기존 Pydantic 스키마 | XGrammar 제약 포맷 | 코드 위치 |
|---|---|---|---|
| `P1` / `P1+B` 일반 ReAct 턴 | `Action` (+ 도구별 인자) | `action` | `agents/p1.py` |
| `P1` / `P1+B` 마지막(강제 최종) 턴 | `FinalAction` | `final_action` | `agents/p1.py` |
| `P1+A` / `M` 1차 계획 턴 | `PlanResponse` | `plan_response` | `agents/plan_once.py` |
| `M` 계획 수정(repair) 턴 | `PlannedResponse` | `planned_response` | `agents/strategies.py` |
| `M` 직접 답 수정(repair) 턴 | `DirectResponse` | `direct_response` | `agents/strategies.py` |
| `P1+B` 최종 답 수정(repair) 턴 | `FinalAction` | `final_action` | `agents/strategies.py` |
| `P1+B` `check_inputs` 수정(repair) 턴 | `CheckArgs` | `check_args` | `agents/strategies.py` |
| `P1+B` `execute_plan` 수정(repair) 턴 | `PlanArgs` | `plan_args` | `agents/strategies.py` |

- **`P0` 제외:** `P0`는 평문 기준선이고 v1 실패도 2건뿐이므로 정규식 제약을 추가하지 않고 v1 OFF 결과를 기준선으로 유지한다.

### 2-3. 평가셋 v2 실험 구성 (2트랙, 전부 3회 통일)

| 트랙 | Drive 하위 폴더 | 조건 | `constrained_decoding` | `constrained_repair` | 총 실행 수 |
|---|---|---|---:|---:|---:|
| **Track A (본 v2)** | `json4_all_on/` | `P1`, `P1+A`, `P1+B`, `M` | `True` | `True` (repair 턴까지 ON) | 1,104건 (92×4×3) |
| **Track B (진단용)** | `m_initial_only/` | `M` | `True` | `False` (1차만 ON, repair OFF) | 276건 (92×1×3) |
| **OFF 기준선** | v1 동결본 재사용 | `P0`, `P1`, `P1+A`, `P1+B`, `M` | `False` | — | 1,380건 (기존 완료) |

---

## 3. dev 40문항 사전 검증 결과 (`run5_xgrammar_v1schema_40q`, Go 확인)

- **비교 대상:** `run3_pr18_40q_full`(OFF, 커밋 `3c9cc62`) vs `run5_xgrammar_v1schema_40q`(ON, 커밋 `2b4699e`, `v1-strict-schema`) 및 진단용 `run5_xgrammar_v1schema_40q_m_initial_only`.
  - Colab GPU 할당량 관계로 dev OFF는 기존 `run3`을 기준선으로 비교했다. `run3`과 동결본(`3a3e6c7`)의 유일한 코드 차이는 PR #20(`agents/tools/check_inputs.py` 4줄, D07 보완)이며 dev에서는 `P1+B` `D029` 1건에만 영향을 준다.

| 지표 (dev 40문항 = 수치 30 + 정보 부족 10) | `P1` (OFF → ON) | `P1+A` (OFF → ON) | `P1+B` (OFF → ON) | `M` (OFF → ON) | `M` 진단 (1차만 ON) |
|---|---|---|---|---|---|
| **전체 정확도** | 30.0% → **30.0%** | 32.5% → **35.0%** | 20.0% → **25.0%*** | 32.5% → **35.0%** | **35.0%** |
| 원본 수치 정답률 (30문항) | 20.0% → **20.0%** | 20.0% → **23.3%** | 3.3% → **10.0%*** | 20.0% → **23.3%** | **23.3%** |
| 정보 부족 정답률 (10문항) | 60.0% → **60.0%** | 70.0% → **70.0%** | 70.0% → **70.0%** | 70.0% → **70.0%** | **70.0%** |
| 오거절률 (↓) | 33.3% → **13.3%** | 10.0% → **10.0%** | 26.7% → **13.3%** | 10.0% → **10.0%** | **10.0%** |
| **`failed` 합계 (건)** | 0 → **0** | 9 → **4** | 14 → **11** | 10 → **5** | **5** |
| └ 형식 실패 (`json`/`schema`/`repair_out`) | (내부 `action_error` 32→**7**) | **7 → 0** | **5 → 0** | **7 → 0** | **0** |
| └ 실행/검증 실패 | 0 → 0 | 2 → 4 (`plan_exec`) | 9 → 11 | 3 → 5 (`repair_val`) | 5 (`repair_val`) |
| 문항당 추론 시간 (초) | 32.91 → **29.86** | 8.02 → **7.92** | 36.50 → **31.04** | 9.86 → **11.42** | **11.47** |
| 문항당 LLM 호출 수 | 4.55 → **4.22** | 1.00 → **1.00** | 4.95 → **4.25** | 1.20 → **1.30** | **1.30** |
| 문항당 입력 토큰 | 14,933 → **13,722** | 3,499 → **3,499** | 17,941 → **15,472** | 4,657 → **5,447** | **5,447** |
| 최대 VRAM (`nvidia-smi`, GB) | 9.79 → **9.79** | 7.03 → **7.03** | 10.25 → **9.73** | 7.64 → **8.38** | **8.38** |

*\*`P1+B` +2정답 중 `D029` 1건은 PR #20 영향, `D005` 1건이 순수 제약 디코딩 효과.*

### Go 판정 근거 요약
1. **형식 실패 0건 수렴:** `P1+A`(7→0), `M`(7→0), `P1+B` repair 출력 실패(5→0) 모두 0건으로 해소됐고, `P1` 내부 `action_error`도 32→7건으로 급감했다.
2. **정답률 손실 없음 및 A/B 경계 보존:** `P1` 정확도 하락 0건(30.0% 유지), `P1+A`·`M` 모두 `P1` 대비 +5.0%p(35.0%). `P1+A`의 `plan_execution_failed` 4건(`D010`, `D024`, `D035`, `D039`)은 의도대로 실행 단계 오류로 남아 `M`의 B 수정과 경계가 섞이지 않았다.
3. **무결성·호환성·환경 일치:** 컴파일 `0.87초`, `callback_mismatches = 0`, `incomplete_measurements = 0`, VRAM 측정 `40/40`. T4 드라이버(`580.82.07`)·CUDA(`13.0`)·Python(`3.13.16`)·`torch 2.14.1+cu130`·D10 패키지 6종이 v1 본실험과 100% 일치.
4. **768토큰 잘림 점검:** `P1+A`, `P1+B`, `M`, 진단용 `M` 모두 0건. `P1` `D012` 2번째 호출에서 닫는 `}` 직전 공백 반복으로 1회(전체 약 400+ 호출 중 1회) 발생했으나 다음 턴에서 정상 복구됐다.
5. **진단용 `M` 동작 검증:** `manifest.json`(`constrained_repair: false`)과 이벤트 로그(`1차 plan_response`, `2차 None`) 정상 분리 확인. dev에서는 repair 턴 JSON 깨짐이 없어 `M 전체 ON`과 동일했으며, v1 평가셋에서는 repair JSON 깨짐이 5건 있었으므로 v2 평가셋에서 repair ON의 순수 효과가 분리된다.

---

## 4. 평가셋 v2 실행 매뉴얼 (`notebooks/09_Constrained_Experiment_Runner.ipynb`)

### 4-1. 노트북 열기
- **Google Colab (`main` 기준):** https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/09_Constrained_Experiment_Runner.ipynb
- **Google Colab (`exp/constrained-decoding` 브랜치 기준):** https://colab.research.google.com/github/reangma/finQA/blob/exp/constrained-decoding/notebooks/09_Constrained_Experiment_Runner.ipynb *(PR 병합 전에는 이 링크 사용)*

### 4-2. 팀원 3인 rep 분담표 (예상 1인당 약 2.3–2.5시간)

| 담당 | `MEMBER_TAG` 예시 | `SELECTED_REPETITIONS` | Track A (`json4_all_on`) | Track B (`m_initial_only`) | 예상 합계 |
|---|---|---:|---:|---:|---:|
| 팀원 1 | `junseong_rep1` | `[1]` | 368건 (약 2.0–2.2h) | 92건 (약 18–20m) | 약 2.3–2.5h |
| 팀원 2 | `jongchan_rep2` | `[2]` | 368건 (약 2.0–2.2h) | 92건 (약 18–20m) | 약 2.3–2.5h |
| 팀원 3 | `semin_rep3` | `[3]` | 368건 (약 2.0–2.2h) | 92건 (약 18–20m) | 약 2.3–2.5h |

### 4-3. 실행 절차
1. Colab 상단 메뉴에서 **`런타임 > 런타임 유형 변경 > T4 GPU`** 선택.
2. 공유 폴더 사용 시(팀원 공통): 폴더 소유자가 `내 드라이브/finQA_v2_constrained/` 아래에 빈 폴더 `json4_all_on/`, `m_initial_only/`를 미리 만들고 편집자 권한을 공유하며, 공유받은 팀원은 Google Drive 웹의 `공유 문서함`에서 `finQA_v2_constrained` 우클릭 → **`정리 > 바로가기 추가` → `내 드라이브`** 최상위에 추가한다.
3. 첫 번째 코드 셀에서 **본인 몫(`MEMBER_TAG`, `SELECTED_REPETITIONS`)만 수정** (`DRIVE_ROOT`는 기본값 그대로 사용, 상단 `COMMIT`·`REVISION`·`GPU_PACKAGES`는 절대 수정 금지):
   ```python
   DRIVE_ROOT = '/content/drive/MyDrive/finQA_v2_constrained'
   MEMBER_TAG = 'junseong_rep1'   # 팀원마다 반드시 고유한 이름 사용
   SELECTED_REPETITIONS = [1]     # [1], [2], [3] 중 담당 회차
   ```
   - Track A만 먼저 돌리고 Track B를 나중에 돌리고 싶으면 `RUN_TRACK_B_M_INITIAL_ONLY = False`로 껐다가 다음 세션에서 `RUN_TRACK_A_JSON4_ALL_ON = False`, `RUN_TRACK_B_M_INITIAL_ONLY = True`로 실행하면 된다.
4. 위에서부터 순서대로 셀을 실행한다. 각 트랙이 끝나면 자동으로 `inspect`와 `manifest.json` 검증(92문항, 모델·토크나이저 SHA, `v1-strict-schema`, `constrained_repair` 일치)을 수행하고 `fingerprint`를 출력한다.
5. **중간 끊김 재개:** 같은 `DRIVE_ROOT` · `MEMBER_TAG` · `SELECTED_REPETITIONS`에서 `RESUME = True`로만 바꿔 다시 실행한다. 강제 종료로 `.writer.lock`이 남은 경우에만 다른 실행이 없음을 확인한 뒤 잠금 복구 셀(`CONFIRM_OLD_PROCESS_STOPPED = True`)을 실행하고 재개한다.

### 4-4. 주의·금지 사항
- **동일 폴더 동시 쓰기 금지:** 팀원마다 `MEMBER_TAG`를 반드시 다르게 둔다.
- **v1 폴더와 절대 섞지 않기:** `DRIVE_ROOT`는 v1 본실험 폴더(`finQA_main/`)와 완전히 분리한다.
- **환경 변경 시 즉시 중단:** `manifest.json`의 Python/torch/CUDA/드라이버 버전이 팀원 간 다르면 `merge`가 거부된다. v1 본실험과 같은 Colab 이미지일 때 1–2일 내 집중 완료한다.
- **사후 코드 수정 금지:** v2 평가셋 실행을 시작한 뒤에는 코드·스키마·프롬프트를 바꾸지 않는다.

---

## 5. 병합 · 공식 채점 · 보고표 생성 및 해석

세 팀원의 rep 1·2·3이 모두 끝나면 **CPU 런타임**에서 `notebooks/10_Constrained_Analysis.ipynb`([Google Colab에서 바로 열기 (`main` 기준)](https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/10_Constrained_Analysis.ipynb))를 열어 **Track A와 Track B를 각각 따로** 병합·채점한다. (`07_Experiment_Analysis.ipynb`는 v1 동결 커밋 `3a3e6c7` 전용으로 유지하며, `10` 노트북은 세션별 XGrammar `compile_seconds` 측정값 차이만 정규화해 원본 6개 폴더를 건드리지 않고 병합한다.)

1. **Track A (`json4_all_on`) 병합·채점**
   - `SOURCES`: 3명의 `.../finQA_v2_constrained/json4_all_on/<MEMBER_TAG>` 폴더 3개
   - `MERGED` / `EXPORT` / `ANALYSIS`: `.../finQA_v2_constrained/json4_all_on/{merged_final,export_final,analysis_final}`
   - `ALLOW_PARTIAL = False`
   - 확인: `inspect` **1,104 / 1,104** (누락 0), `callback_mismatches = 0`, `incomplete_measurements = 0`, `vram_measured_runs = 276/276`.
2. **Track B (`m_initial_only`) 병합·채점**
   - `SOURCES`: 3명의 `.../finQA_v2_constrained/m_initial_only/<MEMBER_TAG>` 폴더 3개
   - `MERGED` / `EXPORT` / `ANALYSIS`: `.../finQA_v2_constrained/m_initial_only/{merged_final,export_final,analysis_final}`
   - `ALLOW_PARTIAL = False`
   - 확인: `inspect` **276 / 276** (누락 0), `callback_mismatches = 0`, `incomplete_measurements = 0`, `vram_measured_runs = 276/276`.
3. **보고서 해석 프레임 (v1 + v2 병기)**
   - **조건별 제약 디코딩 효과 (`ON − OFF`):** 각 조건(`P1`, `P1+A`, `P1+B`, `M`)의 v2 − v1.
   - **repair 턴 제약 디코딩 효과:** `M (Track A 전체 ON) − M (Track B 1차만 ON)`.
   - **형식 노이즈 제거 후 순수 B 효과:** `M (Track A) − P1+A (Track A)`.
   - **형식 노이즈 제거 후 순수 A 효과:** `M (Track A) − P1+B (Track A)`.
   - **환경 비교 주석:** v1과 v2의 `manifest.json` 환경(T4·드라이버·CUDA·Python·패키지) 일치 여부를 함께 적고, 서로 다른 세션의 T4 인스턴스 간 미세한 클럭 편차 가능성을 해석 주의에 한 줄 명시한다.
