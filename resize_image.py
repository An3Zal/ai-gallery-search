import random
from pathlib import Path

from PIL import Image, ImageOps


# ==================================================
# 1. 이 부분을 직접 수정해주세요!
# ==================================================

# 원본 이미지가 있는 폴더
INPUT_DIR = Path('dataset/fashion')

# 전처리 이미지를 저장할 폴더
OUTPUT_DIR = Path('dataset/resized_fashion')

# CNN 입력 이미지 크기 (가로, 세로)
TARGET_SIZE = (224, 224)

# 리사이즈 방식
# 1: 비율 무시하고 직접 리사이즈
# 2: 비율 유지 + 중앙 크롭
# 3: 비율 유지 + 패딩
RESIZE_MODE = 1

# 전처리할 이미지 수 (전체 이미지에서 무작위로 추출)
MAX_IMAGES = 999999999


# ==================================================
# 2. 이미지 파일 수집
# ==================================================

# 이미지 확장자
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}

image_paths = sorted(
    path
    for path in INPUT_DIR.rglob('*')
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

print(f'전체 이미지 수: {len(image_paths)}')


# ==================================================
# 3. 무작위 이미지 선택
# ==================================================

selected_count = min(
    MAX_IMAGES,
    len(image_paths)
)

# 파일명 순번의 자릿수 계산
number_digits = len(str(selected_count))

image_paths = random.sample(
    image_paths,
    selected_count
)

print(f'전처리 대상 이미지 수: {len(image_paths)}')
print(f'이미지 크기: {TARGET_SIZE}')
print(f'리사이즈 방식: {RESIZE_MODE}')


# ==================================================
# 4. 저장 폴더 생성
# ==================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 5. 이미지 전처리
# ==================================================

# 이미지 배경색 (RGB)
BACKGROUND_COLOR = (255, 255, 255)

success_count = 0
fail_count = 0

for index, image_path in enumerate(image_paths):

    try:
        # 이미지 열기
        with Image.open(image_path) as image:

            # 이미지 방향 보정 및 RGB 변환
            image = ImageOps.exif_transpose(image)
            image = image.convert('RGB')

            # ------------------------------------------
            # 방식 1: 비율 무시하고 직접 리사이즈
            # ------------------------------------------
            if RESIZE_MODE == 1:

                resized_image = image.resize(
                    TARGET_SIZE,
                    Image.Resampling.LANCZOS
                )

            # ------------------------------------------
            # 방식 2: 비율 유지 + 중앙 크롭
            # ------------------------------------------
            elif RESIZE_MODE == 2:

                resized_image = ImageOps.fit(
                    image,
                    TARGET_SIZE,
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.5)
                )

            # ------------------------------------------
            # 방식 3: 비율 유지 + 패딩
            # ------------------------------------------
            elif RESIZE_MODE == 3:

                # 비율을 유지하면서 크기 조정
                resized_image = ImageOps.contain(
                    image,
                    TARGET_SIZE,
                    method=Image.Resampling.LANCZOS
                )

                # 목표 크기의 배경 이미지 생성
                canvas = Image.new(
                    'RGB',
                    TARGET_SIZE,
                    BACKGROUND_COLOR
                )

                # 중앙 배치 좌표 계산
                x = (TARGET_SIZE[0] - resized_image.width) // 2
                y = (TARGET_SIZE[1] - resized_image.height) // 2

                # 이미지 붙여넣기
                canvas.paste(
                    resized_image,
                    (x, y)
                )

                resized_image = canvas

            else:
                raise ValueError(
                    f'지원하지 않는 리사이즈 방식: {RESIZE_MODE}'
                )

            # ------------------------------------------
            # 저장
            # ------------------------------------------

            # 순번을 이용한 파일명
            file_name = f'{index + 1:0{number_digits}d}.png'

            # 전처리 이미지 저장
            save_path = OUTPUT_DIR / file_name

            resized_image.save(save_path)

            success_count += 1

            print(f'저장 완료: {save_path}')

    except Exception as e:
        fail_count += 1

        print(f'처리 실패: {image_path} - {e}')


# ==================================================
# 6. 처리 결과
# ==================================================

print()
print('전처리 완료')
print(f'성공: {success_count}장')
print(f'실패: {fail_count}장')
print(f'저장 위치: {OUTPUT_DIR}')