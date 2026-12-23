# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: *(обновится при сдаче)*

## 1. Что сдано / What is submitted
| задача / task | сделано? | файл ответов на test | баллы на test (строка `task points` в выводе metrics.py) |
|---|---|---|---|
| asd, вариант av | в работе | asd_av.csv | |
| asd, вариант v | в работе | asd_v.csv | |
| age | в работе | age.csv | |
| mood | в работе | mood.csv | |
| gestures | план (опц. 3-й) | gestures.csv | |
| pose | план | pose.json | |
| notebook | нет | — | — |
| teach | план | teach.csv | |
| lips | нет | — | — |

Итог `tools/check_submission.py` на test (вставьте последние строки вывода / paste the last lines):
```
(будет заполнено после полного прогона)
```

## 2. По каждой задаче / Per task

### asd

### age

### mood

### (модули / modules)

## 3. Лицензии / Licenses
Для каждой модели и набора данных: лицензия, можно ли поставить в коммерческий продукт.

## 4. Что ещё важно знать / Anything else
- Инференс спроектирован под CPU Raspberry Pi 5 (`linux/arm64`, ONNX Runtime), полностью офлайн.
- Обучение выполняется в Google Colab / Kaggle; локальный ПК не имеет NVIDIA CUDA и физического Raspberry Pi 5.
