from pathlib import Path    # 파일 및 폴더 경로를 관리하는 라이브러리
import pandas as pd

# ==================================================
# 1. 데이터셋 경로 및 라벨 설정
# ==================================================

# 카테고리별 데이터셋 경로와 정답 라벨을 튜플로 설정
dataset_info = {
    'fashion': ('dataset/fashion dataset', 0),
    'food': ('dataset/food (popular restaurant) dataset', 1),
    'travel': ('dataset/travel dataset', 2),
    'information': ('dataset/information dataset', 3),
    'coupon': ('dataset/coupon dataset', 4),
    'people' : ('dataset/people dataset', 5),
    'animal' : ('dataset/animal dataset', 6)
}

# 라벨링할 이미지 파일 확장자 지정
image_extensions = {'.png', '.jpg', '.jpeg'}

# 이미지 이름, 카테고리, 라벨을 저장할 빈 리스트
data = []


# ==================================================
# 2. 이미지 수집 및 자동 라벨링
# ==================================================

# 딕셔너리에서 카테고리, 폴더 경로, 라벨을 순서대로 가져오기
for category, (folder, label) in dataset_info.items():

    # 문자열 형태의 폴더 경로를 Path 객체로 변환
    input_dir = Path(folder)

    # 데이터셋 폴더가 존재하지 않으면 오류 발생
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    # rglob('*'): 하위 폴더를 포함한 모든 경로 탐색
    # sorted(): 탐색한 경로를 정렬
    # is_file(): 폴더를 제외한 파일만 선택
    # suffix.lower(): 확장자를 소문자로 변환하여 비교
    image_paths = [
        path for path in sorted(input_dir.rglob('*'))
        if path.is_file()
        and path.suffix.lower() in image_extensions
    ]

    # 수집된 이미지가 없으면 오류 발생
    if not image_paths:
        raise ValueError(f'이미지가 없습니다: {input_dir}')

    # 수집한 이미지마다 카테고리와 정답 라벨 부여
    for path in image_paths:

        # path.name: 전체 경로를 제외한 파일명만 추출
        # append(): 이미지 정보를 리스트에 추가
        data.append({
            'image_name': path.name,
            'category': category,
            'label': label
        })

    # 카테고리별 라벨링 완료 이미지 개수 출력
    print(f'{category}: {len(image_paths)}장 라벨링 완료')


# ==================================================
# 3. DataFrame 생성 및 데이터 검수
# ==================================================

# 리스트에 저장된 전체 이미지 정보를 DataFrame으로 변환
df = pd.DataFrame(data)

# value_counts(): 카테고리별 이미지 개수 계산
print('\n=== 카테고리별 이미지 개수 ===')
print(df['category'].value_counts())

# len(): 전체 데이터 행 개수 확인
# :, : 숫자에 천 단위 쉼표 표시
print(f'\n전체 이미지 개수: {len(df):,}장')

# duplicated().sum(): 중복된 이미지 파일명 개수 계산
print(f'파일명 중복: {df["image_name"].duplicated().sum()}개')

# isna().sum().sum(): 전체 DataFrame의 결측값 개수 계산
print(f'결측값: {df.isna().sum().sum()}개')

# any(): True인 값이 하나라도 존재하는지 확인
# 중복 파일명 또는 결측값이 존재하면 작업 중단
if df['image_name'].duplicated().any() or df.isna().any().any():
    raise ValueError('중복 파일명 또는 결측값이 존재합니다.')

# ==================================================
# 4. CSV 파일 저장
# ==================================================

# 라벨링 결과를 labels.csv 파일로 저장
# index=False: DataFrame 인덱스를 CSV에 저장하지 않음
# encoding='utf-8-sig': 한글 깨짐 방지
# 기존 labels.csv가 존재하면 최신 데이터로 덮어쓰기
df.to_csv('labels.csv', index=False, encoding='utf-8-sig')

# 전체 작업 완료 메시지 출력
print('\n=== 라벨링 및 CSV 저장 완료 ===')