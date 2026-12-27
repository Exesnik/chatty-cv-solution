# Chatty CV Test — Edge Computer Vision Solution (Raspberry Pi 5)

Открытый репозиторий с решением тестового задания инженера компьютерного зрения для настольного робота-собеседника Chatty (CrazyBots).

- Целевая платформа: `linux/arm64`, Raspberry Pi 5, полностью офлайн (`--network none --read-only --tmpfs /tmp:size=2g`).
- Дедлайн сдачи: 15 января 2027.
- Актуальный релиз сдачи: [`v1.2-submission`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.2-submission) (`solution.tar.gz` `372.9 MiB`, `test_outputs.zip`).
- Веса ONNX: [`v1.2-models`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.2-models) (12 файлов, `62.60 МБ`).
- Предыдущие релизы сохранены без изменений: `v1.0` (`0b1c9f9`), `v1.1` (`1815b2e`).

## Состав решения `v1.2` (реальные замеры ARM64 `Neoverse-N2`, Docker `run 52142895578`)

| тип | задача | модель | размер | качество на test (ARM64) | время ARM64 (чистое) |
|---|---|---|---:|---|---|
| обязательно | `asd` (`av`) | `asd_ring_exact_qdq.onnx` + `light_asd_av_head.onnx` (`W=25`, QDQ S8S8) | 2.53 МБ | `6.70/10` (6/7 PASS) | `46.84 мс/шаг` (ORT, `-70%`) |
| обязательно | `asd` (`v`) | `light_asd_vis_ring_fast.onnx` + `light_asd_v_head.onnx` (`W=12`, FP32) | 2.19 МБ | `6.82/10` (6/7 PASS) | `66.94 мс/шаг` (ORT, `-41%`) |
| обязательно | `age` | `age_v5_kd_a.onnx` + `age_v4_c.onnx` (`2x mbv3s@128` KD, z-score) | 12.18 МБ | **`7.18/10` (5/5 PASS)** | `5.82 мс/лицо` (`0.58x`) |
| обязательно | `mood` | `mood_v9_cb.onnx` + `mood_v9_ka.onnx` (`2x mbv3s@128`, z-score) | 12.19 МБ | `5.70/10` (3/4 PASS) | `4.70 мс/лицо` (`0.47x`) |
| модуль 1 | `gestures` | `gestures.onnx` (`mbv3l@160`, Apache-2.0) | 16.85 МБ | `8.38/10` (3/3 PASS) | `10.23 мс/кадр` (`0.34x`) |
| модуль 2 | `pose` | `pose_det.onnx` (`YOLOX-nano@416`) + `pose.onnx` (`RTMPose-s QDQ S8S8`) | 11.33 МБ | `7.69` ARM64 / `7.87` x86 (2/2 PASS) | `63.71 мс/кадр` (`1.06x`) |
| модуль 3 | `notebook` | `notebook_crnn.onnx` (Pure 1D-Conv CTC v4 `64x384`) | 5.33 МБ | `3.21` ARM64 / `3.30` x86 | `203.54 мс/лист` (`0.04x`) |
| не сдаётся | `teach`, `lips` | не реализованы | — | код выхода `3` | — |

Качество по сумме на ARM64 составляет **`55.71` из `80`** (`55.89` на x86). В образе нет AGPL-3.0 зависимостей. Подробный отчёт с метриками, скоростью и лицензиями лежит в [`results.md`](results.md), полный реестр датасетов и сторонних весов в [`TRAINING.md`](TRAINING.md).

## Как воспроизвести

```bash
# Скачать веса v1.2-models в solution/models/ и собрать linux/arm64 образ
gh release download v1.2-models --repo Exesnik/chatty-cv-solution --dir solution/models --pattern "*.onnx" --clobber
docker buildx build --platform linux/arm64 -f docker/Dockerfile -t chatty-cv-solution:latest --load .
docker save chatty-cv-solution:latest | gzip > solution.tar.gz

# Проверка причинности и детерминизма ASD
python scripts/test_asd_causality.py

# Проверка официальным скриптом задания
python tools/check_submission.py solution.tar.gz
```
