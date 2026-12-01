import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np

from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


# ==================================================
# 0. 환경 설정
# ==================================================

DATASET_PATH = "./image_features_resize.csv"
RANDOM_STATE = 42

dataset_info = {
    "fashion": 0,
    "food": 1,
    "travel": 2,
    "information": 3,
    "coupon": 4,
    "people": 5, 
    "animal": 6
}

# 레이블 → 카테고리 이름 매핑
label_map = {value: key for key, value in dataset_info.items()}

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==================================================
# 1. 데이터셋 로드 및 확인
# ==================================================

df = pd.read_csv(DATASET_PATH)

df.info()

# 전체 결측치 개수
print(f"Total Missing Values: {df.isna().sum().sum()}")

# 결측치가 존재하는 속성과 개수
missing = df.isna().sum()
print(missing[missing > 0])


# ==================================================
# 2. 데이터셋 분리
# ==================================================

# 독립변수 및 종속변수 분리
X = df.drop(columns=["image_name", "label"]).astype("float32")
y = df["label"].astype("int32")

# Train / Validation / Test 분리 (70 : 15 : 15)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=RANDOM_STATE
)

X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=RANDOM_STATE
)

print(f"Train Dataset: {len(X_train)}")
print(f"Validation Dataset: {len(X_valid)}")
print(f"Test Dataset: {len(X_test)}")


# ==================================================
# 3. MLP 모델 구성
# ==================================================

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),

    layers.Dense(
        128,
        activation="relu"
    ),
    layers.Dropout(0.3),

    layers.Dense(
        64,
        activation="relu"
    ),
    layers.Dropout(0.3),

    layers.Dense(
        len(dataset_info),
        activation="softmax"
    )
])


# ==================================================
# 4. 모델 컴파일
# ==================================================

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Early Stopping 설정
early_stopping = EarlyStopping(
    monitor="val_loss",
    mode="min",
    patience=10,
    min_delta=0.0001,
    restore_best_weights=True
)

# 모델 구조 출력
model.summary()


# ==================================================
# 5. 모델 학습
# ==================================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_valid, y_valid),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)


# ==================================================
# 6. 학습 결과 시각화
# ==================================================

# Accuracy
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()
plt.tight_layout()
plt.show()

# Loss
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()
plt.tight_layout()
plt.show()


# ==================================================
# 7. 모델 평가 함수
# ==================================================

def evaluate_model(
    X: pd.DataFrame,
    y: pd.Series,
    name: str
) -> pd.DataFrame:

    print(f"\n========== {name} Evaluation ==========")

    # 모델 성능 평가
    loss, accuracy = model.evaluate(X, y, verbose=0)

    print(f"{name} Loss: {loss:.4f}")
    print(f"{name} Accuracy: {accuracy:.4f}")

    # 최종 레이블 예측
    y_pred = model.predict(X, verbose=0).argmax(axis=1)

    # 분류 성능 평가
    print("\n[Classification Report]")

    print(classification_report(
        y,
        y_pred,
        labels=list(dataset_info.values()),
        target_names=list(dataset_info.keys()),
        digits=4,
        zero_division=0
    ))

    # 혼동행렬
    ConfusionMatrixDisplay.from_predictions(
        y,
        y_pred,
        labels=list(dataset_info.values()),
        display_labels=list(dataset_info.keys()),
        cmap="Blues"
    )

    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # 예측 결과 구성
    result = pd.DataFrame({
        "image_name": df.loc[y.index, "image_name"],
        "actual": y,
        "predicted": y_pred
    })

    # 잘못 분류된 데이터 추출
    result = result[
        result["actual"] != result["predicted"]
    ].copy()

    # 레이블 → 카테고리 이름 변환
    result["actual"] = result["actual"].map(label_map)
    result["predicted"] = result["predicted"].map(label_map)

    # 인덱스 초기화
    result = result.reset_index(drop=True)

    # 오분류 결과 출력
    print("\n[Incorrect Predictions]")
    print(f"Total: {len(result)}")
    print(result.to_string(index=False))

    return result


# ==================================================
# 8. Validation 데이터 평가
# ==================================================

valid_result = evaluate_model(
    X_valid,
    y_valid,
    "Validation"
)


# ==================================================
# 9. Test 데이터 평가
# ==================================================

test_result = evaluate_model(
    X_test,
    y_test,
    "Test"
)

# ==================================================
# 10. 모델 저장
# ==================================================

# MODEL_SAVE_PATH = "./TResNet_L_mlp_model.keras"

# model.save(MODEL_SAVE_PATH)

# print(f"Model Saved: {MODEL_SAVE_PATH}")

# ==================================================
# 11. Integrated Gradients 함수 정의
# ==================================================

TOP_K = 20
STEPS = 128
MIN_SCORE = 0.5

baseline = tf.zeros(X_train.shape[1], dtype=tf.float32)

# Softmax 적용 전 Logit 추출
feature_model = keras.Model(
    inputs=model.inputs,
    outputs=model.layers[-1].input
)

output_layer = model.layers[-1]


def integrated_gradients(
    X: pd.DataFrame,
    label: int
) -> np.ndarray:

    inputs = tf.convert_to_tensor(
        X.to_numpy(),
        dtype=tf.float32
    )

    differences = inputs - baseline
    gradient_sum = tf.zeros_like(inputs)

    for alpha in (np.arange(STEPS) + 0.5) / STEPS:

        interpolated = baseline + alpha * differences

        with tf.GradientTape() as tape:
            tape.watch(interpolated)

            features = feature_model(interpolated, training=False)

            logits = (
                tf.matmul(features, output_layer.kernel)
                + output_layer.bias
            )

            target = tf.reduce_sum(logits[:, label])

        gradient_sum += tape.gradient(target, interpolated)

    return (differences * gradient_sum / STEPS).numpy()


# ==================================================
# 12. 카테고리별 긍정적 기여 속성 분석
# ==================================================

importance_results = {}

y_pred = model.predict(X_valid, verbose=0).argmax(axis=1)

for category, label in dataset_info.items():

    # 올바르게 분류된 이미지 추출
    X_category = X_valid.loc[
        (y_valid == label) & (y_pred == label)
    ]

    if X_category.empty:
        continue

    contributions = integrated_gradients(X_category, label)
    values = X_category.to_numpy()

    # 검출 점수가 높고 긍정적으로 기여한 속성만 선택
    positive = np.where(
        (values >= MIN_SCORE) & (contributions > 0),
        contributions,
        0
    )

    importance = pd.DataFrame({
        "feature": X_category.columns,
        "importance": positive.mean(axis=0),
        "mean_score": values.mean(axis=0),
        "detection_rate": (values >= MIN_SCORE).mean(axis=0)
    })

    importance = importance[
        importance["importance"] > 0
    ].sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance_results[category] = importance

    print(f"\n[{category.upper()}]")
    print(importance.head(TOP_K).to_string(index=False))


# ==================================================
# 13. 카테고리별 대표 세부 속성 출력
# ==================================================

for category, importance in importance_results.items():

    features = importance["feature"].head(TOP_K)

    print(f"\n[{category.upper()}]")
    print(", ".join(f'"{feature}"' for feature in features))