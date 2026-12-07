# V3 사후 단일 B 검증 재설계 (`P1+B` 대칭성 보정) 설계 및 Colab 실행 가이드

이 문서는 기존 `P1+B`의 ReAct 루프 내 반복 검증 비대칭 문제를 해결하여, 제안 발표 원래 설계("계산·추론 실행이 끝난 뒤 결과 도출 직전에 B 자동 검사를 1회 수행하고 오류 시 최대 1회 수리")와 `M`의 사후 검증 구조에 1:1로 맞춘 **V3 `P1+B` 재설계 스펙 및 Colab 실행·병합 절차**를 정리한다.

---

## 1. 재설계 배경 및 2×2 대칭 절제 구조

### 기존(`v1`·`v2`) `P1+B`의 비대칭 문제
- **`M`의 검증 위치:** `검색 → 일괄 읽기 → 전체 계획(A) → 일괄 실행 → [최종 결과 반환 직전 B 1회 검증·최대 1회 수리] → 종료`
- **기존 `P1+B`의 검증 위치:** ReAct 루프 내부에서 `execute_plan`(또는 자율 `check_inputs`)을 호출할 때마다 `b_tool`이 자동으로 `check_inputs` 검증과 수리를 즉시 수행하고 검증 예산을 선예약(`final_validation_budget_reserved`)한 뒤, 마지막 `b_decide`에서 또 한 번 `check_inputs`를 수행했다. 또한 초기 시스템 프롬프트에도 검증 안내 문구가 추가되어 초기 ReAct 탐색 경로 자체가 `P1`과 달라졌다.
- 이로 인해 `M − P1+B`(전략 A 기여)와 `P1+B − P1`(전략 B 기여) 비교에 **검증 개입 시점·횟수·프롬프트 차이**가 교란 요인으로 섞여 있었다.

### V3 `P1+B` 재설계 핵심 (`agents/strategies.py`, 커밋 `b87867b`)
1. **ReAct 구간 완전 동일화 (`decide ↔ tool`):**
   - 초기 프롬프트를 `P1`과 100% 동일한 `build_p1_messages(question)`로 통일했다(`P1+A`와 `M`이 동일한 `planning_messages(question)`를 공유하는 것과 동일한 원칙).
   - `b_tool`에서 루프 내 자동 `check_inputs` 호출, 루프 내 수리(`request_repair`), 조기 도구 유예(`tool_deferred`)를 모두 제거했다. `execute_plan`(및 계획이 포함된 자율 `check_inputs`) 호출 시에는 호스트 HMAC 실행 기록(`remember_calculation`)만 수동 추적한다.
   - 따라서 greedy(`do_sample=False`) 하에서 후보 최종 답(`FinalAction`)이 생성되는 시점까지의 ReAct 궤적은 `P1`과 100% 일치한다.
2. **결과 도출 직전 단일 사후 B 게이트 (`decide → verify → END`):**
   - ReAct가 `FinalAction` 후보를 생성하면 종료(`END`) 직전에 전용 LangGraph 노드 `verify`(`verify_b`)를 **딱 1회** 통과한다.
   - `final_check`(`check_inputs`) 결과가 `passed` 또는 `partial`이면 추가 LLM 호출 없이 즉시 `validated_final_<status>`로 종료한다(정상 경로 추가 비용: LLM 0회, `check_inputs` 도구 1회 — `M`과 동일).
   - `final_check` 결과가 명확한 기계적 오류(`failed`)일 때만 문항 전체 최대 1회 수리(`request_repair`, `repair_count = 1`)를 수행한다:
     - **계획/실행 단계 오류 포함 시(`_needs_plan_repair == True`):** `M`의 계획 수리와 동일하게 `PlannedResponse`(`response_format='planned_response'`, LLM 1회 + `execute_plan` 재실행 1회 + `check_inputs` 재검증 1회)로 전체 계획과 단위를 수정·재실행·재검증한다.
     - **계획 오류 없이 최종 답·단위·인용만 불일치하거나 직접 조회(`plan=None`)인 경우:** `FinalAction`(`response_format='final_action'`, LLM 1회 + `check_inputs` 재검증 1회, 기존 호스트 실행 기록 HMAC 재사용)으로 최종 응답을 수정·재검증한다.
   - 수리 후 재검증에서도 `failed`이면 `repair_validation_failed`로 종료한다.

### 보정된 2×2 요인 절제 구조

| 추론·계획 정책 \ 사후 B 검증 게이트 | **검증 없음** | **결과 도출 전 B 1회 검증·최대 1회 수리** |
|---|---|---|
| **자율 반복 추론 (ReAct)** | `P1` | **`P1+B` (V3)** |
| **일괄 계획·실행 (전략 A)** | `P1+A` | **`M`** |

- **`M − P1+B (V3)`:** 동일한 사후 1회 B 게이트 위에서 순수 **전략 A(일괄 계획)** 효과 측정
- **`P1+B (V3) − P1`:** 동일한 ReAct 궤적 위에서 순수 **전략 B(사후 1회 검증·수리)** 효과 측정
- **`M − P1+A`:** 동일한 일괄 계획 궤적 위에서 순수 **전략 B(사후 1회 검증·수리)** 효과 측정

---

## 2. 동결 유지 항목 (v1·v2와 100% 동일)

- **평가셋·채점기:** 92문항(`data_processed/eval_questions.jsonl`, `manifest.json`), 채점기(`scoring/score.py`, `D04`) 변경 0건 (`answer_sha256`, `scorer_sha256` 100% 일치).
- **모델·생성·예산:** `Qwen/Qwen2.5-7B-Instruct` 4-bit nf4, SHA `a09a35458c702b33eeacc393d103063234e8bc28`, `do_sample=False`, `max_new_tokens=768`, `MAX_LLM_CALLS=8`, `MAX_TOOL_CALLS=8`.
- **제약 스키마·패키지·환경:** `CONSTRAINED_SCHEMA_VERSION = 'v1-strict-schema'`(변경 없음), Colab Tesla T4, `order='random'`, `seed=42`, `warmup_calls=1`, `cache_policy='gc_cuda'`, `synchronize=True`, D10 패키지 6종 + `xgrammar==0.2.9`.
- **기존 조건 재사용:** `P0`(v1, 276건) 및 `P1`·`P1+A`·`M`(v2 Track A, 각 276건)은 코드와 실행 경로가 변경되지 않았으므로 재실행하지 않고 V3 `P1+B`(276건)와 결합한다.

---

## 3. Colab 실행 매뉴얼 (`notebooks/12_V3_P1B_Experiment_Runner.ipynb`)

### 3-1. 노트북 열기
- **Google Colab (`main` 브랜치 기준):** https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/12_V3_P1B_Experiment_Runner.ipynb
- **Google Colab (`exp/v3-p1b-posthoc` 브랜치 기준 — `main` 병합 전):** https://colab.research.google.com/github/reangma/finQA/blob/exp/v3-p1b-posthoc/notebooks/12_V3_P1B_Experiment_Runner.ipynb

### 3-2. 분담 및 예상 소요 시간 (`P1+B` 단일 조건 = 총 276건)

| 담당 | `MEMBER_TAG` 예시 | `SELECTED_REPETITIONS` | Track A (`p1b_posthoc_on`) | 예상 소요 시간 |
|---|---|---:|---:|---:|
| 팀원 1 | `junseong_rep1` | `[1]` | 92건 | 약 40–50분 |
| 팀원 2 | `jongchan_rep2` | `[2]` | 92건 | 약 40–50분 |
| 팀원 3 | `semin_rep3` | `[3]` | 92건 | 약 40–50분 |

*(참고: 1인이 단독으로 실행할 경우 `SELECTED_REPETITIONS = [1, 2, 3]`으로 두면 한 세션에서 약 2.0–2.3시간 내에 276건 전체를 완료할 수 있다.)*

### 3-3. 실행 절차
1. 브랜치 `exp/v3-p1b-posthoc`(또는 `main` 병합본)가 GitHub `reangma/finQA` 원격 저장소에 푸시되어 있는지 확인한다.
2. Colab에서 **`런타임 > 런타임 유형 변경 > T4 GPU`**를 선택한다.
3. 첫 번째 코드 셀에서 **`MEMBER_TAG`와 `SELECTED_REPETITIONS`만 수정**한다(`COMMIT = 'b87867be25370a30d4a2bb488659d94e52bf3aff'`, `REVISION`, `GPU_PACKAGES`는 수정 금지).
4. 위에서부터 순서대로 실행하면 완료 즉시 `inspect`와 `manifest.json` 무결성 검증(92문항, 커밋·`source_sha256`, 모델 SHA, `v1-strict-schema`)이 자동 수행된다.

---

## 4. 병합 · 공식 채점 · 최종 5조건 통합표 생성 (`notebooks/13_V3_P1B_Analysis.ipynb`)

- **Google Colab (`main` 브랜치 기준):** https://colab.research.google.com/github/reangma/finQA/blob/main/notebooks/13_V3_P1B_Analysis.ipynb
- **Google Colab (`exp/v3-p1b-posthoc` 브랜치 기준 — `main` 병합 전):** https://colab.research.google.com/github/reangma/finQA/blob/exp/v3-p1b-posthoc/notebooks/13_V3_P1B_Analysis.ipynb

1. rep 1·2·3이 모두 완료되면 **CPU 런타임**에서 위 노트북을 연다.
2. `TRACK_A_SOURCES = None` 기본값을 두면 `finQA_v3_p1b_posthoc/p1b_posthoc_on/` 아래의 팀원 폴더들을 자동 탐색하여 `merged_final`(**276 / 276건**), `export_final`, `analysis_final`을 생성한다.
3. 마지막 셀을 실행하면 `analysis_final/` 아래에 다음 최종 산출물이 자동 저장·출력된다:
   - `report.md`, `comparison.csv`, `analysis.json` (V3 `P1+B` 단독 공식 채점 결과)
   - **`unified_5cond_report.md`**, **`unified_5cond_comparison.csv`** (`P0` + `P1, P1+A, P1+B(V3), M` 최종 5조건 통합 공식 보고표·`P1` 대비 보고 문장·절제표)
   - `P1+B` 재설계 전(`V2`)·후(`V3`) 정량 대조 및 92문항 쌍대 승패표
