# V3: P1+B 설계 결함 수정 (최종 답 사후 검사)

v1 공식 본실험(D12, `exp-freeze-v1`)과 v2 제약 디코딩 후속 실험은 **그대로 둔다.**
V3는 `P1+B` 한 조건만 새 코드로 다시 돌려, 기존 표 옆에 별도 행으로 보고한다.
다른 조건(`P0`, `P1`, `P1+A`, `M`)은 v1(제약 디코딩 OFF) 또는 v2(ON) 결과를 재사용한다.
**2026-12-07 팀 결정: ON 트랙만 돌리고, v2 Track A와 합쳐 최종 발표 표로 쓴다(7절).**

- 상태: **dev 스모크 3회 완료(코드 `b001477`), ON 본 실행 대기** ([논의 사항 Q13](./discussions.md))
- 브랜치: `exp/v3-p1b-final-check` (PR 없음)
- 실행 노트북: `notebooks/11_V3_P1B_Runner.ipynb`

## 1. 왜 고치나

v1 `P1+B`는 ReAct 도중 **매 계산마다** 검사하고, 그 검사·수정이 공통 예산(LLM 8 / Tool 8)을 같이 썼다.
프롬프트에도 B 전용 안내가 들어가 있었다. 그래서 `P1+B − P1` 차이에 "검사 효과" 말고도
① 프롬프트 차이, ② 검사가 ReAct 예산을 잡아먹는 효과가 섞였다.
수정 범위도 M(재계획 → 재실행 → 재검사)과 달라 B와 M을 같은 축으로 비교하기 어려웠다.

## 2. V3 동작

1. **ReAct 단계는 P1과 완전히 같다.** 같은 프롬프트(`build_p1_messages`, B 안내 없음),
   같은 `decide`, 같은 도구 노드, 같은 예산(8/8). 중간 `execute_plan`이나 모델이 스스로 부른
   `check_inputs`는 검사·수정하지 않는다(계산 기록만 수동으로 추적).
   따라서 greedy 디코딩에서 검사 직전까지의 궤적은 P1과 같다.
2. **P1이 LLM 최종 답을 낸 경우에만**(종료 사유 `llm_final_*`) 사후 검사를 한다.
   이때 ReAct가 끝난 뒤 **별도 예산**을 준다: LLM +2, Tool +3
   (`POST_CHECK_LLM_CALLS`, `POST_CHECK_TOOL_CALLS`).
3. 검사(`check_inputs`)는 최종 답 + 마지막 계산 계획/실행 기록을 본다.
   - 통과 → 종료 사유 `validated_final_<status>`.
   - 실패 → **수정 1회**(M과 같은 방식). 모델은 둘 중 하나를 낸다.
     - `execute_plan`(새 계획) → 호스트가 실행 → 최종 답 전용 LLM 호출 1회 → 재검사
     - `final`(새 최종 답) → 재검사
   - 재검사 실패 → `repair_validation_failed`.
     수정 응답이 검색·읽기·검사 도구이거나 JSON이 깨지면 → `repair_output_failure`.
4. 하네스 실패(JSON 오류 반복, 예산 소진 등 `llm_final_`이 아닌 종료)는 P1과 똑같이 끝나고 검사하지 않는다.

| 항목 | v1 P1+B | V3 P1+B |
|---|---|---|
| 프롬프트 | P1 + B 안내 | P1과 동일 |
| 검사 시점 | 매 계산 + 최종 | 최종 답 1회 |
| 검사·수정 예산 | 공통 8/8 안에서 | ReAct 8/8과 별도(+2 / +3) |
| 수정 범위 | 계산 또는 답 하나 | M과 같음: 재계획 → 재실행 → 재검사, 또는 답 교체 |
| 수정 횟수 | 문항당 최대 1회 | 문항당 최대 1회 |

## 3. 코드 변경

- `agents/harness.py`: `Session.llm_limit`, `Session.tool_limit` 추가(기본 8/8). 사후 검사 단계에서만 늘린다.
- `agents/plan_once.py`, `agents/verification.py`: 상수 대신 세션 한도를 본다(기본값이 같아 다른 조건의 동작은 그대로).
- `agents/strategies.py`: P1+B 부분 재작성(`b_post_check`, `PostCheckRepair` 등). `M`은 그대로.
- 테스트: `tests/test_b_post_check.py` 신규. 예전 동작을 검사하던 `test_b_plan_args_repair.py`, `test_b_state_budget.py`는 삭제.
  CPU 단위 테스트 336개 통과.
- dev 스모크 후 수정(커밋 `9860fa3`): B 수정 프롬프트에 두 가지 응답 형태를 명시하는 안내문 추가. 6절 참고.
- dev 스모크 2차 후 수정(커밋 `b001477`): B 수정 단계에 '실행 결과를 반올림하지 말고 그대로 답하라' 한 줄 추가. 6절 참고.

## 4. 실행 방법 (Colab T4)

`notebooks/11_V3_P1B_Runner.ipynb`를 연다. 각자 `MEMBER_TAG`와 `SELECTED_REPETITIONS`만 바꾸고 **런타임 > 모두 실행**을 누른다.
기본값(`RUN_DEV_SMOKE = False`, `RUN_ON_TRACK = True`)이면 ON 본 실행만 돈다. `RUN_DEV_SMOKE = True`이면 스모크만 돌고 본 실행 셀은 건너뛴다.

**0단계 (한 명만, 약 10분):** `RUN_DEV_SMOKE = True`로 dev 10문항(답할 수 있는 8 + 정보 부족 2)에 `P1+B`만 돌린다.
요약 셀이 시스템 오류 0건, 콜백 불일치 0건, `repair_output_failure` 절반 미만이면 "통과"로 판정한다.
통과하면 모두 `RUN_DEV_SMOKE = False`로 두고 본 실행을 한다. "확인 필요"가 나오면 본 실행 전에 팀에 공유한다.

| 트랙 | 설정 | 건수 | 비교 대상 |
|---|---|---|---|
| **ON (최종 발표용)** | `constrained_decoding=True`, `constrained_repair=True` | 92 × 3 = 276 | v2 Track A |
| OFF (사용 안 함, 12/07 팀 결정) | `constrained_decoding=False` | 92 × 3 = 276 | v1 공식 표 |

- 3명이 rep 1·2·3을 나눠 맡는다. 1인 약 40~60분 예상.
- 노트북 기본값: `RUN_OFF_TRACK = False`, `RUN_ON_TRACK = True`. `RUN_ON_TRACK`이 켜져 있으면 dev 스모크도 ON으로 돈다.
- `main_experiment=False`, `conditions=['P1+B']`로 돈다(v2 Track B와 같은 방식). 모델 SHA, 시드, 순서, 워밍업, `gc_cuda`, 8/8, 768토큰은 v1과 같다.
- 결과는 v1/v2와 **다른 Drive 폴더**에 저장한다. 코드 해시가 달라 v1 저장소와 병합되지 않는다(정상).
- 병합·채점은 V3 ON 저장소만 따로 한다. `10_Constrained_Analysis.ipynb`의 `run_merge_and_analysis`와 같은 방식(`expected_total=276`)을 쓴다.

## 5. 결과를 볼 때

- **기본 확인:** V3 ON의 "검사 전 답"(첫 `automatic_validation` 직전의 최종 답)이 v2 Track A `P1` 답과 거의 같아야 한다.
  greedy라 원칙적으로 같지만, GPU 비결정성 때문에 일부 다를 수 있다.
- **B 효과:** `V3 ON P1+B − v2 Track A P1` = 사후 검사·수정 1회의 순수 효과.
- **비용:** 추가 LLM/Tool 호출과 지연은 `repair_cost` 이벤트와 metrics로 따로 집계된다.
- 발표·보고서에서 v1 표의 P1+B 값은 바꾸지 않는다. V3는 "설계 수정 후 재실험" 행으로 따로 적는다.

## 6. dev 스모크 기록

### 1차 (2026-12-07, 코드 `da9e4fa`, Colab T4, dev 10문항)

| 종료 사유 | 건수 |
|---|---|
| `validated_final_answered` | 3 (D001, D008, D032) |
| `validated_final_insufficient_evidence` | 3 (D003, D005, D031) |
| `repair_output_failure` | 3 (D002, D004, D006) |
| `repair_validation_failed` | 1 (D007) |

- 시스템 오류 0, 콜백 불일치 0, 사후 검사 10/10 실행. 노트북 판정은 "통과"였지만 **수정 4건 중 3건이 형식 오류로 끝나** 원래 답까지 잃었다.
- 원인: 모델이 재계획(`execute_plan`)과 답 고치기를 한 응답에 섞었다. `execute_plan` 옆에 `result`(D004, D006)나
  `calculation_summary`(D002)를 같이 넣어 엄격 파서가 거절했다(`extra_forbidden`).
  수정 계약이 두 형태의 합집합이라 기존 프롬프트의 "Top-level fields" 줄이 `(see schema)`로만 나와, 어떤 형태를 고를지 안내가 없었다.
- D007: 원래 계획이 지원하지 않는 연산자를 썼고, 재계획에서도 같은 문제가 나와 재검사에서 실패했다. 모델 한계로 보고 그대로 둔다.
- D032(정보 부족 문항)에 10.2로 답했고 검사를 통과했다. v1과 같은 검사 기준의 한계로, 새 문제는 아니다.

### 수정 (코드 `9860fa3`)

- B 수정 프롬프트에만 안내문(`POST_CHECK_REPAIR_GUIDANCE`)을 추가했다. "(1) 재계획: `action/tool/arguments` 세 키만,
  결과는 다음 호출에서 따로 묻는다" / "(2) 답 고치기: `action/result` 두 키만" 중 정확히 하나를 고르라고 적는다.
- M의 수정 프롬프트는 한 글자도 바뀌지 않는다(테스트로 확인). 파서도 그대로 엄격하다. 섞인 응답은 여전히 `repair_output_failure`다.
- 노트북 `11_V3_P1B_Runner.ipynb`의 `COMMIT`을 `9860fa3c4457544ab7fe644390e1d394553f1e81`로 바꿨다.

### 2차 (2026-12-07, 코드 `9860fa3`, 같은 10문항)

| 종료 사유 | 1차 | 2차 |
|---|---|---|
| `validated_final_answered` | 3 | 3 (D001, D008, D032) |
| `validated_final_insufficient_evidence` | 3 | 3 (D003, D005, D031) |
| `repair_output_failure` | 3 | **1** (D002) |
| `repair_validation_failed` | 1 | **3** (D004, D006, D007) |

- 형식 오류는 3건에서 1건으로 줄었다. 안내문이 효과가 있었다.
- 남은 D002는 JSON 따옴표 하나가 빠진 오타(`json_parse_failure`)다. 제약 디코딩 OFF에서는 막을 수 없다(ON 트랙이면 막힌다).
- D004, D006: 계산은 맞았다(55/73 = 0.7534…, 2150/3278 = 0.6558…). 하지만 모델이 답을 75.34, 65.59로 **반올림**해서
  `answer_mismatch`로 걸렸다. 수정 단계에서 같은 계획을 다시 실행한 뒤에도 또 반올림해서 재검사에 떨어졌고, 결국 답이 None이 됐다.
  M은 계산 결과를 Python이 그대로 답으로 쓰므로 이 문제가 없다.
- D007: 1차와 같다(지원하지 않는 연산자). 모델 한계.

### 수정 (코드 `b001477`, 팀원 결정: "반올림 안내 추가 후 3차")

- B 수정 안내문과 재계획 후 최종 답 안내(`REPAIRED_PLAN_FINAL_NOTICE`)에 `NO_ROUNDING_RULE` 한 줄을 추가했다.
  "마지막 실행 결과를 반올림하지 말고 그대로 답하라. 결과가 비율이고 질문이 %를 묻는 경우에만 결과×100을 `%` 단위로, 역시 반올림 없이."
- 공식 채점은 상대오차 1% 이내와 % 변환을 허용하므로(`scoring/score.py`), 반올림하지 않은 답 때문에 정확도가 떨어질 일은 없다.
- P1 단계와 M의 프롬프트는 그대로다. 검사 기준(`check_inputs`)도 그대로다.
- 노트북 `COMMIT`을 `b00147742c6ae0cb5156d992a50b60e341fd0d23`로 바꿨다.

### 3차

- 같은 10문항을 새 폴더(`MEMBER_TAG = 'semin_smoke3'`)로 다시 돌린다.
- **결과가 어떻든 더 손대지 않고 OFF 본 실행으로 넘어간다**(dev 문항으로 프롬프트를 계속 맞추는 것을 막기 위해 여기서 멈춘다).

결과 (2026-12-07, 코드 `b001477` 실행 확인):

- 종료 사유가 2차와 똑같았다(answered 3, insufficient 3, `repair_output_failure` 1, `repair_validation_failed` 3).
- D004, D006은 반올림 금지 안내를 받고도 다시 75.34, 65.59로 답했다. 원래 검사와 재검사 모두 `answer_mismatch`였다.
  즉 이 모델은 안내 한 줄로는 % 답의 반올림 습관을 고치지 않는다.
- 정한 대로 더 손대지 않는다. 본 실행은 이 코드(`b001477`)로 한다. 트랙은 7절 결정에 따라 ON.

### 본 실행 전에 알고 갈 것

- 검사에 걸린 % 문항은 수정에 실패하면 답이 None이 된다. P1이었다면 반올림된 원래 답(채점상 정답일 수 있음)을 냈을 것이다.
  그래서 **V3 P1+B가 P1보다 낮게 나올 수 있다.** 이것은 "v1과 같은 엄격한 검사 기준에서는 사후 검사가 맞는 답도 잃는다"는 결과로 보고한다.
- 분석할 때 손실 문항을 따로 센다. 검사 전 답이 채점상 정답인데 최종이 None인 경우가 손실이고, 그중 원인이 `answer_mismatch`(반올림)인 것을 따로 본다.

## 7. 최종 발표 결정 (2026-12-07, 팀 결정)

- **OFF 트랙은 돌리지 않는다.** V3 `P1+B`는 ON 트랙(제약 디코딩, v2 Track A와 같은 조건)으로만 돌린다. 코드는 `b001477`.
  - ON이면 dev 스모크 D002 같은 JSON 오타(`json_parse_failure`)는 제약 디코딩으로 막힌다.
  - 반올림(`answer_mismatch`) 문제는 ON에서도 남을 수 있다(6절 "본 실행 전에 알고 갈 것").
- **최종 발표 표:** v1 `P0` + v2 Track A `P1`·`P1+A`·`M` + V3 ON `P1+B`.
  - v2 Track A 값(정확도): `P1` 33.7%, `P1+A` 32.6%, `M` 30.4%, `P0` 16.3%(v1) — [constrained_followup README](../reports/constrained_followup/README.md).
  - 코드 커밋이 달라 `merge`로 한 저장소에 합칠 수 없다. 각각 병합·채점한 뒤 표만 합친다(합친 분석 노트북은 3 rep이 끝난 뒤 만든다).
- **발표에서 말할 것:** v1/v2 `P1+B`는 설계 결함(검사가 ReAct 예산을 같이 쓰고 프롬프트가 P1과 달랐음)이 있었고 실패했다는 것만 짧게 말한다.
  v1/v2 `P1+B` 숫자는 표에 따로 넣지 않는다. 이어서 V3 재설계(최종 답 사후 검사 1회 + M 방식 수정, 별도 예산)와 그 결과를 보여 준다.
- **실행 순서:** (선택) 한 명이 ON dev 스모크 1회(스모크 셀까지만) → 3명이 rep 1·2·3 ON 본 실행 → 합친 분석.
- **분석:** `notebooks/12_V3_Final_Analysis.ipynb`(CPU 런타임, `런타임 > 모두 실행`).
  Drive에서 V3 ON rep 폴더를 자동으로 찾아(코드 커밋·92문항·`P1+B`·ON으로 거름) 병합·채점하고, v1/v2 공식 산출물과 합쳐 최종 표를 만든다.
  V3 `P1+B` vs v2 `P1` 문항별 획득/손실과 사후 검사·수정의 획득/손실(원인 issue 포함)도 출력하고, 저장소에 올릴 파일을 zip으로 내려받는다.

## 8. 결과 (2026-12-07, ON 276건)

자세한 표와 해석은 [reports/v3_p1b_on/README.md](../reports/v3_p1b_on/README.md).

- 병합 276/276, 콜백 불일치 0, rep 1·2·3 문항별 결과 100% 일치.
- **검사 전 답이 v2 `P1`과 92문항 모두 같았다** → ReAct를 P1과 같게 둔 설계가 의도대로 동작. 차이는 전부 사후 검사·수정 몫.
- 정확도 v2 `P1` 33.7% → V3 `P1+B` 22.8% (−10.9%p). 획득 0, 손실 10.
- 검사 실패 45건: 원래 오답 32건은 하나도 못 고침(24건은 `failed`로 바뀜), 원래 정답 13건 중 10건을 잃음(주원인 `answer_mismatch` 반올림).
- 오답 50 → 27로 줄었지만 정답도 23 → 13. 시간 ×1.32, LLM 호출 +0.86회.
- 결론: 설계 결함을 고쳐 검사 효과만 떼어 보니, 엄격한 사후 검사 + 수정 1회는 이 7B 모델에서 정확도를 올리지 못했다.
