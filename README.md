# AIS 이상항적 탐지 (2021)

AIS 항적에서 뽑은 특징값으로 이상항적을 이진 분류한 실험 노트북입니다. 2021년 7월에 작업한 기록입니다.

## 데이터 (저장소에 포함하지 않음)

내부 PostgreSQL DB에서 2021년 4월 항적 데이터 1,020,989건을 불러와 AIS 선종 테이블과 결합했습니다. 결합 후 데이터는 968,234건입니다. 각 행은 선박 하나의 시간 구간(`tm1`~`tm2`)입니다.

| 컬럼 | 내용 |
|---|---|
| `change_cnt`, `change_cnt2` | 변경 횟수 집계값 2종 |
| `min_cog`, `max_cog` | COG(대지침로) 관련 최소/최대값 |
| `avg_sog`, `min_sog`, `max_sog` | SOG(대지속력) 관련 평균/최소/최대값 |
| `nm` | AIS 선종, 원-핫 인코딩 (37개 범주) |
| `abnormal` | 라벨: `ab` → 1, `no` → 0 (정상 938,149건 / 이상 30,085건) |

전처리:
- `min_cog`, `max_cog` 결측값(330건)은 0으로 채웠습니다.
- 입력 특징 44개(수치 7개 + 선종 37개)를 `MinMaxScaler`로 정규화한 뒤 학습:테스트를 7:3으로 나눴습니다.

## 모델

- **로지스틱 회귀** (scikit-learn 기본 설정): 테스트 정확도 0.99986
- **DNN** (Keras, Dense 20 → 10 → 1, ReLU/sigmoid, RMSprop, binary cross-entropy, 50 에폭): 테스트 손실 약 7.6e-11

학습한 DNN 모델은 `abnormal_test_20210706.h5`로, 스케일러는 `scaler.save`로 저장했습니다(저장소에는 포함하지 않음).

## 비식별화

- DB 접속정보(호스트, 계정, 비밀번호)와 테이블명은 환경변수(`DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_PORT`)와 일반적인 이름으로 바꿨습니다.
- 셀 출력의 선박 식별번호(MMSI)는 가명(`VESSEL_0001` 등)으로 바꿨습니다.
- 서버 경로는 지웠습니다. 원본 데이터와 학습된 모델 파일은 포함하지 않았습니다.

## 실행 환경

Python 3.7, pandas, numpy, psycopg2, scikit-learn, TensorFlow 2.x (Keras), seaborn
