# Ноутбуки обучения (Google Colab / Kaggle)

Запланированные ноутбуки (GPU T4 / P100):

1. `01_age_mood_train.ipynb` — обучение, калибровка порогов/fairness и экспорт ONNX (FP32 + INT8) для `age` и `mood`.
2. `02_teach_pose_gestures.ipynb` — экспорт и валидация `pose` (COCO 17 keypoints), `teach` (few-shot эмбеддинги + порог `unknown`) и `gestures` (HaGRIDv2).
3. `03_asd_train.ipynb` — обучение и экспорт **строго причинных** моделей активного говорящего (`asd_v` и `asd_av`) на AVA-ActiveSpeaker train (с исключением фильмов `data/asd/test/manifest.tsv`) + `dev`.

> **Важно:** данные задания не хранятся в репозитории. Подключайте `chatty_dev_images.zip` (и `chatty_test_images.zip` **только для оценки**) из личного Google Drive.
