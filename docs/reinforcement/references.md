# 강화학습 설계 근거와 참고문헌

[문서 색인](../../README.md) · [공통 설계](design.md) · [실험 기록](experiments.md)

정책의 적용 시점과 자료의 발행 시점을 함께 읽는다. 공식 규정은 해당 운영 기간의 조건을 확인하는 데 쓰고, 모형의 수치에는 별도의 출처나 검증 기록을 붙인다. 인용 ID는 문서가 개정되어도 재사용하지 않는다.

## 서울 운영 자료

| ID | 원문과 확인 위치 | 채택할 근거 | 해석 범위 |
| --- | --- | --- | --- |
| O01 | 서울특별시의회, 2025, [자전거이용 활성화 조례 심사자료 5쪽](https://mas.smc.seoul.kr/attach/record/SEOUL/appendix/a11/A0068953.pdf?time=20260625010933#page=5) | 2025년 8월 기준, 전년 동기간 거치율 200% 이상 또는 30% 이하인 곳에서 과다·과소 각 220곳 선정, 3개월마다 재선정 | 당시 대상 선정 방식이다. 연도별 명단·동률 처리·집계 세부식은 추가 확인한다. 200%는 시민 반납을 금지하는 상한이 아니다. |
| O02 | 서울시설공단, 2026-05-04, [공공자전거 따릉이 재배치 시민참여 안내](https://sisul.or.kr/open_content/publicity/bbs/bbsMsgDetail.do?bcd=pub_news&msg_seq=970) 중 참여 시간·적립 기준·유의사항 | 2026-05-04~11-30, 평일 07~09시와 17~19시, 공휴일 제외. 과다 대여·부족 반납 각 100M, 두 조건 충족 시 200M. 일 400M·월 5,000M·연 30,000M 한도. 추가 요금 및 부족 지점 반납 후 5분 이내 재대여 제외 | 과거 날짜에 적용한다면 제도 모의실험으로 표기한다. 참여 실적에서 행동 변경 확률을 바로 구할 수 없다. 개인 자격·누적 사용액이 없으면 재현하지 못한 조건을 밝힌다. |

### 서울 반납과 배송 운영 근거

2026-12-21 확인. 아래 자료는 [서울 입력과 비교 조건](experiments.md#서울)의 검토 근거다. 발표 시 운영 연도와 자료의 성격을 구분한다.

| ID | 원문과 확인 위치 | 확인 내용 | 해석 범위 |
| --- | --- | --- | --- |
| O03 | 서울시설공단, [자전거 반납은 어떻게 하나요?](https://www.sisul.or.kr/open_content/opensquare/bbs/bbsMsgDetail.do?bcd=faq&msg_seq=485&pgno=7) 중 만차 시 안내, 적용 시작일 미확인 | 거치대가 모두 차면 가까이에 스탠드를 세워 반납하도록 안내한다. | D-22의 거치대 초과 반납을 뒷받침한다. 물리적 수용 한계나 숫자로 정한 반납 상한은 확인할 수 없다. |
| O04 | 서울시설공단, 2024-10-04, [일반직 자전거관리직 공개채용 공고 2쪽](https://www.50plus.or.kr/upload/im/2024/10/027679ab-94f9-4f84-a4e2-087f31ff7759.pdf#page=2) 중 배송 직무 | 당시 배송센터 11곳과 서울 전역 대여소가 근무지다. 오전·오후 시차제에 주말·공휴일 편성과 필요시 야간 투입이 가능하다. | 당시 근무지 수다. 센터별 관할·차량 수·위치와 이후 연도 편성은 별도 확인한다. |
| O05 | 서울시50플러스재단, 2025, [제2025-026호 공고 2쪽](https://www.50plus.or.kr/upload/im/2025/01/9697586b-edc4-4f53-a800-a54fc90c7a7d.pdf#page=2) 중 서울시설공단 공공자전거운영처 배송직 | 해당 기간제 근무 조건은 하루 8시간·주 40시간이다. 편성 예시는 07:00~16:00, 13:00~22:00이고 필요시 22:00~익일 06:00 야간 투입이 가능하다. | 근무시간과 실제 차량 가동시간을 구분한다. 13~16시 동시 가동 대수, 휴게·복귀 시간, 야간 운행 빈도는 미확인이다. |
| O06 | 서울특별시의회, 2023, [제321회 교통위원회 제5차 서울시설공단 행정사무감사](https://ms.smc.seoul.kr/cast/viewer/record.do?key=bc8a34811c264382b7117d46d7be3d374b143f2e42547bcbe5ea935b1fd6943fa8f65bba1d2d3d33&pos=437) 중 김혜지 위원 질의와 공공자전거운영처장 답변 | 당시 배송 정규직 136명에 3~11월 기간제 98명을 추가했다. 현장 경험상 최대한 많이 처리한 하루의 예로 1인당 약 10개 대여소·120대를 언급했다. | 계절별 자원 규모와 모의 작업량을 점검할 과거 참고치다. 인원은 동시 운행 차량 수와 다르며 120대를 일평균·강제 상한·차량 적재량으로 사용하지 않는다. |

### 대전 운영 자료

**대전**은 타슈의 공식 지급 규칙·실측 차량 운영자료를 확보하기 전까지 서울 제도와 별개로 취급한다. 실험 포인트(P)와 실제 적립 마일리지(M)의 등가성은 확인되지 않았다.

**N01 · 대전 도입 계획 보도** · 중도일보, 2026-12-15, [대전 타슈 내년 어떻게 달라지나](https://www.joongdo.co.kr/web/view.php?key=20261215010005296). 본문의 2027년 이용 실적 기반 마일리지 연계 계획과 시 관계자의 AI 재배치·시설 관리 활용 설명을 구분한다. AI가 지급 대상을 선정한다는 근거로 사용하지 않는다. 해당 공문 원문과 세부 지급 기준은 미확인이다.

## 데이터와 구현

| ID | 원본 및 확인 위치 | 사용 범위와 제약 |
| --- | --- | --- |
| D01 | 서울특별시 [대여 이력 OA-15182](https://data.seoul.go.kr/dataList/OA-15182/A/1/datasetView.do) · [시간별 재고 OA-22382](https://data.seoul.go.kr/dataList/OA-22382/F/1/datasetView.do) · [대여소 정보 OA-13252](https://data.seoul.go.kr/dataList/OA-13252/F/1/datasetView.do) · [서울 수집 기록](../../seoul.md) | 건별 시각, 기준판, 자정 재고, 이후 정각 대조. 실제 거절된 요청과 차량별 작업 이력은 확인할 수 없다. |
| D02 | [타슈 원본과 정제 기록](../../daejeon.md) · [대전 수집 목록](../daejeon/01-data-catalog.md) · [정제 절차](../daejeon/02-preprocessing.md) | 건별 운행·위치·월별 내부 ID·10분 실적. 실험에 쓰는 초기 재고와 거치대 수는 추정 정확도를 검증한 값이 아니다. |
| I01 | [개발 이력](RF.md), 통합 코드 `d45d35ab`의 `src/ai_backend/rebalancing/` | 결정 시점, 관측, 정책, 보상, 입력·측정 한계를 확인한 기준판. 각 수치의 실제 실행 시점은 [실험별 기록](experiments.md)을 따른다. |
| I02 | [엔진·학습 실행법](../rebalancing/README.md) · [화면과 API](../../README.md) · [FieldOps 대조](../rebalancing/api-check.md) | 내부 구현과 계약 검증 범위다. 서울시나 타슈의 실제 트럭 운영 사양으로 인용하지 않는다. |
| I03 | 모두타 FieldOps팀, `FieldOps_기능명세서.md` 초안. 표제 2026-12-17 개정, 본문 12월 19일 결정 포함. 0.4 R-FOP-04, 0.5, F-FOP-09·13, 5장 D-FOP-12·33과 미정 항목. 제공본 SHA-256 앞 12자리 `72c0dd4a12f4` | 지역 공통 업무 규칙과 공동 시험 제안. 내부 전달본이며 공개 URL이 없다. 현장 실측치와 구분한다. |
| I04 | 모두타 FieldOps팀, `FieldOps_API명세서.md`, 2026-12-19, 기준 커밋 `e24e18a`. 1.1, 3.6~3.7, 4.1, 5장, 7장. 제공본 SHA-256 앞 12자리 `e34f4602270f` | 내부 전달본이며 공개 URL이 없다. Prediction이 사용하는 운행 현황·재배치 이벤트의 FieldOps 측 정의다. Prediction의 실제 변환은 미확인이다. |
| I05 | 모두타 AI팀, `feat/simulation-platform`의 `41ac8efe`. `src/ai_backend/api/`의 요청·응답, 서울 추론, `rebalancing/fieldops/`의 작업량·경로·차량 처리와 `uv.lock` | [연동 결정표](fieldops.md)와 [소형 사례](experiments.md#fo-c01)의 구현 기준. Java 배차와 운영 메시지 전송은 미검증이다. |
| I06 | [대전 지도학습 분할](../../src/ai_backend/features/daejeon_periods.py) · [모델 기간 검사](../../src/ai_backend/rebalancing/evaluation/periods.py) · [시험 이력](../../src/ai_backend/rebalancing/evaluation/holdout.py) | P65·67·78의 코드 근거다. 지역별 월 제한과 팀 전체 실험 이력 확인을 구분한다. |
| I07 | [서울 정답 생성](../../src/ai_backend/training/build_targets.py) · [요청](../../src/ai_backend/api/prediction_input.py) · [계획](../../src/ai_backend/api/full_plan.py) | 추정 칸별 근거와 관측 시각 검사, 공동 정책 지역 제한을 확인했다. T−2분의 정확한 수집은 Prediction과 대조해야 한다. |
| I08 | 2026-12-23 팀의 ⑭ 결정 · [기간·관측](design.md#기간과-관측-경계) · [실험과 판정](experiments.md#실험-우선순위) | 기간·시드·반응 가정, 성공 수치 후보와 날짜별 Bootstrap 횟수는 프로젝트 설정이다. 서울 운영 공문이나 논문에서 검증된 임계값으로 인용하지 않는다. |

## 선행 연구

**R01 · 인센티브와 이동 의향**

Fukushige, Fitch & Handy (2022). [Can an Incentive-Based approach to rebalancing a Dock-less Bike-share system Work? Evidence from Sacramento, California](https://doi.org/10.1016/j.tra.2022.07.011). *Transportation Research Part A*, 163, 181–194. 이용자 설문과 선택 모형을 바탕으로 보상액·추가 이동 부담을 함께 고려할 근거를 제공한다. 새크라멘토의 무거치식 전기자전거 조사여서 한국의 100P 수락률이나 거리 계수로 직접 환산하지 않는다.

**R02 · 미관측 수요**

Liu & Pelechrinis (2021). [Excess demand prediction for bike sharing systems](https://doi.org/10.1371/journal.pone.0252894). *PLOS ONE*, 16(6), e0252894. 초과 수요 추정 절을 참고한다. 이용 이력만으로 빈 대여소에서 포기한 사람을 볼 수 없다. 서울 정각 재고로는 10분 내내 비었는지 확정하기 어려워 추정 수요를 별도 조건으로 검증한다.

**R03 · 재고 변화와 운영 개입**

Médard de Chardon & Caruso (2015). [Estimating bike-share trips using station level data](https://doi.org/10.1016/j.trb.2015.05.003). *Transportation Research Part B*, 78, 260–279. 대여소별 재고 흐름과 재배치량의 관계를 참고한다. 모두타의 정각 잔차 분석은 자체 검토안이다. 잔차만으로 정비·회수·측정 오차와 트럭 재배치를 분리할 수 없다.

**R04 · 정책 갱신**

Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 3절. 정책 확률비가 크게 변하는 방향의 학습 이득을 제한하는 목적함수를 참고한다. 대여소별로 제한한 뒤 평균하는 방식은 모두타가 선택한 변형이며 원 논문의 성능이 그대로 보장되지 않는다.

**R05 · 행동의 상대적 가치**

Schulman et al. (2015). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). 시간에 걸친 보상과 가치 추정치로 행동의 상대적 이점을 구한다. 도시 전체의 이점을 개별 대여소에 어떻게 배분할지는 프로젝트의 별도 결정이다.

### R06 국내 반납지 변경 선택실험

신드린(2025.8), [이용자 기반 공유자전거 재배치를 위한 인센티브 요인 연구](https://k-knowledge.kr/srch/read.jsp?id=276089909), 서울시립대학교 도시과학대학원 교통관리학과 공학석사 학위논문. 2026-12-22에 제공받은 원문을 대조했다. 아래 쪽수는 인쇄면 기준이다. [⑦ 시민 반응 설계](design.md#시민-반응과-배차)와 [P15 비교 절차](experiments.md#시민-반응과-지급-검증)에 적용한다.

| 확인 위치 | 연구에서 관측하거나 추정한 값 | 모두타 적용 범위 |
| --- | --- | --- |
| 25~28쪽 표 3-5와 조사 방법, 부록 61~78쪽 | 2025년 5월 따릉이 이용 경험자 129명이 1인당 24번 기존 통행과 대체 반납 조건 중 하나를 선택했다. 기준 통행의 보상은 0원이다. 거리 증가량(m)과 보상(원)은 각각 0부터 1,000까지 200 간격이다. | 변경된 반납지를 수락할 의향에 대한 반복 응답이다. 대여 결정, 제도 인지율, 실제 주행 기록에 직접 적용할 수 없다. 총 이동거리 증가량과 대여소 간 직선거리에도 차이가 있다. |
| 34쪽 표 4-3과 본문 | 전체 3,096회 중 대체 통행 1,557회(50.3%). 비채택 사유는 복수 응답으로 이동시간 90명(70%), 낮은 보상 60명(47%)이었다. | 50.3%는 여러 조건을 합친 선택 비율이다. 100P 수락률, 시민 인지율 또는 절편 보정 목표로 사용하지 않는다. |
| 36쪽 표 4-4, 43쪽 표 4-5와 44·48쪽 해석 | 2차 이항 로짓에서 보상은 +0.002/원(오즈비 1.002), 총 이동거리 증가는 −0.004/m(오즈비 0.996)로 보고됐다. 둘 다 p < 0.001이다. 1차 표도 같은 표시 자릿수에서 부호와 값이 같다. | 표의 반올림된 두 기울기만 사용한다. 표에 절편이 없고 다른 공변량도 있어 원모형의 절대 확률을 복원할 수 없다. 100원은 설문에 없는 중간값이다. |
| 43~48쪽 표 4-5·4-6과 목적별 비교 | 46쪽의 출근 대비 퇴근 오즈비는 1.716이다. 평소 500m 이하 이용자와 10km 초과 이용자의 비교는 5.135, 제안받은 주거지와 공원 비교는 0.601이다. | 통행 목적과 시각, 개인의 평소 거리와 한 번의 운행거리, 제안 위치와 평소 반납 위치는 각각 다른 변수다. 대리변수만으로 개인별 계수를 적용하지 않는다. |
| 50~51쪽 한계 | 응답자 이질성, 실제 운영비·재배치 효과, 도로·환경, 대여 방향 검증에 한계가 있다. | 서울 반납 행동의 민감도 분석에 우선 사용한다. 대전 적용과 정책의 운영비 절감은 별도 검증한다. |

**원문 대조 시 유의점**. 28쪽의 유형별 수집 부수 합은 151부이며 유효 129부와의 조정 내역이 해당 단락에 없다. 유형별 가중치를 복원하지 않는다. 34쪽 표와 본문에서 거절 사유 하위 두 항목의 순서가 엇갈린다. 46쪽과 48쪽은 통행 목적의 기준 범주 설명이 달라, 46쪽에 직접 명시한 출근 대비 비교만 인용한다. 표 4-5의 0으로 표시된 표준오차를 불확실성이 없다는 의미로 해석하지 않는다.

**⑪ 적용 근거 · 2026-12-23** · 신드린(서울시립대, 2025) 표 4-5의 금액·추가 이동거리 계수는 [P36](experiments.md#행동-실험과-일정)에서 후보별 기대 차액을 비교하는 데 쓴다. 100·200P의 크기와 5등급 대응은 모두타의 실험 설정이다. 절편·환산율·대여 전이와 인지율은 [민감도 가정](action.md#시민-반응과-지급)으로 구분한다.

팀 원문 `Mileage_기능명세서.md`의 R-MIL-02, F-MIL-05·06, D-MIL-02·03·09·14·16·25·33·45와 5.2를 대조했다. 방향·금액 결정 권한과 지급 심사를 나누고, 명세상 100P 첫 실험 협의안과 AI의 차등 지급 설계를 [FO-22~23](fieldops.md#행동-연동-협의)에 분리했다. `FieldOps_기능명세서.md` D-FOP-03은 5대 분할과 1~4대 잔량을 명시한다.

**계수 환산**. 다른 속성이 같을 때 반올림된 추정치로 계산한 100원 증가의 오즈비는 `exp(0.2) ≈ 1.221`, 100m 증가의 오즈비는 `exp(−0.4) ≈ 0.670`이다. 100원과 50m의 효과가 식에서 상쇄되는 것은 두 기울기의 비율에 따른 계산이다. 실제 추가 이동거리·최대 수용거리나 수락 확률의 퍼센트포인트 변화로 해석할 수 없다.

### 시민 반응과 운영 평가의 보조 근거

| ID | 연구와 확인 위치 | 설계에 쓰는 범위 |
| --- | --- | --- |
| R07 | Ban & Hyun(2019), [Designing a User Participation-Based Bike Rebalancing Service](https://www.mdpi.com/2071-1050/11/8/2396), 4.1절·그림 5 | 서울대 인근 모집 174명의 추가 보행거리별 요구 보상 설문이다. 거리 부담의 방향을 참고하며 특정 포인트의 실제 수락률은 추정하지 않는다. |
| R08 | Inaba 외(2024), [쓰쿠바 시 공유자전거 인센티브 모의실험](https://www.jstage.jst.go.jp/article/jsteproceeding/44/0/44_399/_article/-char/ja), 399~403쪽 공개 초록 | 시민의 재고 조정 비중이 높아져도 수지가 계속 좋아지지는 않았다. 과잉 개입과 트럭 재작업은 모두타에서 검증할 가설로 둔다. |
| R09 | Chung, Freund & Shmoys(2018), [Bike Angels](https://doi.org/10.1145/3209811.3209866), 뉴욕 프로그램 평가 및 대여소 지정 주기 분석 | 기존 이용과 추가 유도 효과를 구분하고 주기를 비교할 근거다. 모두타의 10·30·60분 조건은 자체 설계다. |
| R10 | Singla 외(2015), [Incentivizing Users for Balancing Bike Sharing Systems](https://ojs.aaai.org/index.php/AAAI/article/download/9251/9110#page=6), 6쪽 베타 운영의 제안 수락과 보행거리 분석 | 실제 제안에 대한 수락과 설문 의향을 구별하고 거리 구간별로 집계한다. 해외 참여자 반응률을 한국 이용자에게 그대로 적용하지 않는다. |

기존 R01은 대여·반납의 이동 부담을 구분하는 근거로 유지한다. O01·O02의 운영 규정, R06의 설문 결과, 모두타의 반응 가정과 실험 결과를 구별한다.

### 트럭 개입률과 공동 정책

2026-12-22에 [⑨ 설계](design.md#fieldops-트럭-재배치와-배차)와 [P23 비교](experiments.md#트럭-개입과-배차-검증)에 반영한 선행연구다. 아래 네 연구에서 서울의 긴급 수거 기준 250%를 도출하지 않았다. ⑪의 15개 공동 행동 및 반복 50% 개입 효율은 P23·32~35에서 별도로 확인할 가설이다.

| ID | 자료와 확인 범위 | 적용 근거와 해석 한계 |
| --- | --- | --- |
| R11 | Liang 외(2024), [A Reinforcement Learning Approach for Dynamic Rebalancing in Bike-Sharing Systems](https://www.cirrelt.ca/documentstravail/cirrelt-2024-04.pdf#page=23), CIRRELT-2024-04, 그림 4와 전후 논의 | DQN에서 **수용량 대비 목표 재고율** 세 조합(0·50·100%, 10·50·90%, 15·50·85%)을 비교했다. 10·50·90%의 학습 양상을 긍정적으로 평가했다. 논문의 0%는 목표 재고 0대다. 단계 수의 우열이나 모두타의 재고 차이 해소율 50%를 검증한 결과로 쓰지 않는다. |
| R12 | Liang, Silva, Aloise, Jena(2024), [Dynamic rebalancing for Bike-sharing systems under inventory interval and target predictions](https://doi.org/10.1016/j.ejtl.2024.100147), DROB-I·DROB-T 목적함수 | 권장 구간 이탈과 목표 재고 편차를 구분한다. 모두타에서는 경계 복구와 절반 해소의 비교 가설로 옮긴다. 두 수리 모형을 그대로 구현하지 않으며 대여와 반납 실패를 따로 확인한다. |
| R13 | Staffolani 외(2025), [A Cost-Aware Adaptive Bike Repositioning Agent Using Deep Reinforcement Learning](https://www.mircomusolesi.org/papers/tist25_cabra.pdf#page=8), CABRA와 Full Space PPO 비교 | 차량의 목적지·수량 후보를 제한한 연구다. 실행 불가·중복 행동 제한을 대조하는 근거로 삼는다. 모두타 정책은 차량별 경로를 고르지 않아 같은 제한을 그대로 적용할 수 없다. |
| R14 | Cai 외(2026), [Hybrid Scheduling Optimisation for Bike-Sharing Systems With User Participation](https://doi.org/10.1049/itr2.70270), 초록·4절 샤먼 78개 지점 사례 | 시민 참여와 차량 작업의 비용을 함께 비교한 사례다. 모두타의 기존 9개 또는 ⑪의 15개 공동 행동이나 서울·대전 비용 절감률을 입증하지 않는다. |
| R15 | Foerster 외(2017), [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926) | 다른 행동을 고정하고 한 행동의 기여도를 비교하는 COMA의 근거다. P63의 혼합 이점은 별도 가설이다. |
| R16 | Sun 외(2022), [Trust Region Bounds for Decentralized PPO Under Non-stationarity](https://arxiv.org/abs/2202.00082) | 독립 확률비와 전체 정책 변화 제한을 검토한다. 모두타의 지점별 평균이나 ε=0.2에 대한 성능 보장은 없다. |
| R17 | Huang·Ontañón(2020), [A Closer Look at Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/abs/2006.14171) | 금지 행동 마스킹의 근거다. 서울의 주야간 허용 집합은 운영 설계에서 정한다. |

## 서울 독립 시험 자료

2026-12-22에 2026년 상반기 자료의 제공 범위를 확인했다. 아래 목록은 공개 범위에 대한 근거다. 실제 시험에 쓸 수 있는지는 각 파일의 시간 범위·결측·이전 실험 사용 이력을 확인한 뒤 판정한다.

| ID | 원문과 확인 위치 | 적용 범위와 한계 |
| --- | --- | --- |
| SRC01 | 서울특별시, 2026, [대여소별 공공자전거 대여가능 수량 1시간 단위](https://data.seoul.go.kr/dataList/OA-22382/F/1/datasetView.do) 파일 목록 | 확인한 최근 분기는 2025년 4분기다. 2026년 1·2분기 파일은 재확인이 필요하다. |
| SRC02 | 서울특별시, 2026년 조회, [최근 시간대별 대여가능 수량](https://data.seoul.go.kr/dataList/OA-20447/A/1/datasetView.do) 조회 범위 | 최근 7일 범위다. 2026년 상반기는 당시 저장한 원본이나 별도 제공 자료가 필요하다. |
| SRC03 | 기상청, 2026년 조회, [동네예보 초단기실황](https://data.kma.go.kr/data/rmt/rmtList.do?code=400&pgmNo=570) 참고사항과 조회 요소 | 5km 격자, 조회 전월까지, UTC 기준이다. 2026년 1~6월은 조회 범위에 든다. 서울에 필요한 격자별 요소와 공개 시차는 별도로 확인한다. |

## 기술 문서

| ID | 확인할 부분 | 적용 |
| --- | --- | --- |
| T01 | [Gymnasium Env](https://gymnasium.farama.org/api/env/)의 `reset`·`step` | 하루 종료와 중도 종료를 구분한다. |
| T02 | [SB3 다중 행동 분포](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/distributions.html) · [PPO 갱신](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/ppo/ppo.html) · [MaskablePPO 지원 공간](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html) | 다중 행동의 로그 확률 합산, PPO 비율 계산, 금지 행동 처리 방식을 대조한다. 실제 채택 경위와 합성 검사는 [RF 12~15단계](../../RF.md#12-가변-대여소-관측과-공동-행동-검증)에 있다. |
| T03 | [Google OR-Tools 차량 적재 제약](https://developers.google.com/optimization/routing/cvrp) | 적재 제약과 경로 배정 원리를 참고한다. 트럭 용량과 이동 속도는 모의 설정이다. |
| T04 | [OpenAI Spinning Up PPO 구현](https://spinningup.openai.com/en/latest/_modules/spinup/algos/pytorch/ppo/ppo.html)의 버퍼와 정책 갱신 | 이점 표준화와 근사 KL 중단을 참고했다. ⑬은 전체 범주 분포 KL과 별도의 가치 목표를 검토한다. |
| T05 | [Gymnasium 시간 제한 처리](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) | 정상 종료와 중단의 가치 추정을 구분한다. 자정 추가 정산과 연속 검증은 모두타의 실험 규칙이다. |

## 근거가 더 필요한 값

시민 반응 계수, 트럭 운영 조건, 재고 안전 여유, 예산과 보상 가중치는 [설계 결정표](design.md#설계-결정표)에서 관리한다. 새 자료를 찾으면 발행처·연도·대상 지역·표본·단위와 해당 쪽 또는 절을 남기고 적용 범위를 검토한다. 민감도 검사만으로 가정을 실측값으로 승격하지 않는다.
