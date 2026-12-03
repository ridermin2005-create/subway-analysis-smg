import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# --- 1. 데이터 불러오기 -------------------------------------------------------
CSV_PATH = "서울시_지하철호선별_역별_일일승하차_인원_정보.csv"

df = pd.read_csv(CSV_PATH, encoding="cp949")
df.columns = df.columns.str.strip()

cols = ["사용일자", "호선명", "역명", "승차총승객수", "하차총승객수", "등록일자"]
df_sub = df[cols].copy()
print("데이터 크기:", df_sub.shape)

# --- 2. 입력(X)과 정답(y) 정하기 ---------------------------------------------
# 승차 인원으로 하차 인원을 예측하는 단순 선형회귀
X = df_sub[["승차총승객수"]]
y = df_sub["하차총승객수"]

# 학습 80% / 테스트 20% 분리 (random_state로 결과 고정)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- 3. 모델 학습 및 예측 -----------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- 4. 평가지표 계산 ---------------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)  # 평균 절대 오차
mse = mean_squared_error(y_test, y_pred)  # 평균 제곱 오차
rmse = np.sqrt(mse)  # 평균 제곱근 오차
r2 = r2_score(y_test, y_pred)  # 결정계수

print("\n[테스트 데이터 평가 결과]")
print(f"MAE  : {mae:,.2f}")
print(f"MSE  : {mse:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R^2  : {r2:.4f}")

# --- 5. (참고) 직접 계산해서 검증 ---------------------------------------------
err = y_test.to_numpy() - y_pred
mae_manual = np.mean(np.abs(err))
mse_manual = np.mean(err**2)
rmse_manual = np.sqrt(mse_manual)
r2_manual = 1 - np.sum(err**2) / np.sum((y_test - y_test.mean()) ** 2)

print("\n[직접 계산 검증]")
print(f"MAE  : {mae_manual:,.2f}")
print(f"MSE  : {mse_manual:,.2f}")
print(f"RMSE : {rmse_manual:,.2f}")
print(f"R^2  : {r2_manual:.4f}")
