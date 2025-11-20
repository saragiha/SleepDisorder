import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
import joblib
import numpy as np

def train_and_save_balanced_model(file_path):
    print("Memulai proses pelatihan model dengan 3 kelas (Insomnia, Sleep Apnea, None)...\n")
    
    data = pd.read_csv(file_path)

    data['Sleep Disorder'] = data['Sleep Disorder'].fillna("None")

    data = data.drop(columns=['Person ID', 'Age', 'Occupation', 'Gender'])

    target_column = 'Sleep Disorder'

    numerical_features = [
        'Sleep Duration', 'Quality of Sleep',
        'Physical Activity Level', 'Stress Level',
        'Heart Rate', 'Blood Pressure', 'Daily Steps']

    categorical_features = ['BMI Category']

    for col in numerical_features:
        data[col] = pd.to_numeric(data[col], errors='coerce')
        data[col] = data[col].fillna(data[col].median())

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data[target_column])

    print("Label Encoding:", label_encoder.classes_)

    X = data.drop(columns=[target_column])

    y_counts = pd.Series(y).value_counts()
    smallest = y_counts.min()

    print("\n--- Jumlah Sampel Tiap Kelas Sebelum Undersampling ---")
    print(y_counts)

    sampling_strategy_dict = {label: smallest for label in y_counts.index}
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy_dict, random_state=42)

    X_resampled, y_resampled = rus.fit_resample(X, y)
    
    print("\n--- Jumlah Sampel Setelah Undersampling ---")
    print(pd.Series(y_resampled).value_counts())
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=150, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.25, random_state=42
    )

    print("\nMelatih model Random Forest...\n")
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)

    y_test_dec = label_encoder.inverse_transform(y_test)
    y_pred_dec = label_encoder.inverse_transform(y_pred)


    print("\n===============================================")
    print("       HASIL EVALUASI MODEL (3 KELAS)          ")
    print("===============================================")
    print(f"Akurasi Model : {accuracy_score(y_test_dec, y_pred_dec):.4f}\n")

    print("Laporan Klasifikasi:")
    print(classification_report(y_test_dec, y_pred_dec, target_names=label_encoder.classes_))


    joblib.dump(model_pipeline, "model/random_forest_model.pkl")
    joblib.dump(label_encoder, "model/label_encoder.pkl")

    print("\nModel disimpan sebagai: random_forest_model.pkl")
    print("Label Encoder disimpan sebagai: label_encoder.pkl\n")


train_and_save_balanced_model("Sleep_health_and_lifestyle_dataset.csv")
