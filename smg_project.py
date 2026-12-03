import pandas as pd

# --- [셀 1] 한글 폰트 설치 (Colab 전용) -------------------------------------
# 원본 노트북에서는 아래 셸 명령으로 나눔폰트를 설치했습니다.
# 로컬 환경에서는 필요 시 터미널에서 직접 실행하세요 (Ubuntu 기준).
#
#   sudo apt-get install -y fonts-nanum
#   sudo fc-cache -fv
#   rm -rf ~/.cache/matplotlib
#
# matplotlib 그래프에서 한글을 쓸 때만 필요합니다.

# --- [셀 2] 데이터 불러오기 --------------------------------------------------
# 원본의 google.colab files.upload()는 Colab 전용이라 제거했습니다.
# CSV 파일을 이 스크립트와 같은 폴더에 두거나, 아래 경로를 수정하세요.
CSV_PATH = "서울시 지하철호선별 역별 일일승하차 인원 정보.csv"

df = pd.read_csv(CSV_PATH, encoding="cp949")
df.columns = df.columns.str.strip()

print("실제 컬럼명:", df.columns.tolist())

# 실제 컬럼명에 맞게 수정 (승차총승객수 / 하차총승객수)
cols = [
    "사용일자",
    "호선명",
    "역명",
    "승차총승객수",
    "하차총승객수",
    "등록일자",
]
df_sub = df[cols].copy()

print("데이터 크기:", df_sub.shape)
# 노트북의 display()는 .py에서 동작하지 않아 print()로 대체
print(df_sub.head())
