# Tox21: обученный выбор измерений

1 декабря 2026 реализован и выполнен первый bounded-пилот actor для выбора
**молекула + assay**. Это новый работающий компонент Studio: обучение,
раздельные пулы, calibration-only выбор checkpoint, загрузка весов, команда
действия по public observation и воспроизводимый benchmark.

**Actor пока не обгоняет простую стратегию неопределённости.** Сохранены
отрицательный результат и прежний рабочий вариант. Новых исходных данных,
обучения predictor, GPU-запусков, test-оценок и публикаций не было.

## Изоляция данных

Протокол до запуска: `configs/hub/panel/acquisition_v1.json`.
Код: `src/minimol/hub/panel_acquisition.py`, старые численные модули сохранены.
Predictor — замороженный raw-ансамбль трёх seed11/29/47, 892836 параметров.

Используются только молекулы с тремя реально измеренными метками SR-ARE,
SR-MMP, SR-p53. Профиль — any-active в этих assay; это не клиническая токсичность.
Один label-blind hash representative на scaffold, восемь кандидатов в пуле,
12 запросов по одной условной единице стоимости каждый.

- Train: 2033 полных профиля, 1455 scaffold, **181 пул / 1448 кандидатов**,
  7 представителей остаются вне пулов.
- Calibration: 1300 полных профилей, 291 scaffold, **36 пулов / 288 кандидатов**,
  3 представителя остаются вне пулов.
- Validation: прежние неизменные **28 пулов / 224 кандидата**, с теми же
  исходами, структурами и вероятностями, что в raw-ансамбль replay v3.

Проверены train/calibration пересечения по entity и scaffold. После сохранения
actor дополнительно проверены их пересечения с validation-пулами: пересечений
нет. Train-loader отвергает calibration до открытия private outcomes.
Официальный test не скачивался, внутренний heldout не оценивался.

Predictor обучался на том же train: его train-предсказания **in-sample**, не OOF.
Его checkpoint ранее выбирался по validation. Сам actor обучен на train,
его checkpoint выбран только по calibration; эти утверждения не делают весь
исторический pipeline validation-blind. Протокол создавался после предыдущих
development-экспериментов.

## Actor и обучение

Actor имеет **449 параметров**: 12 public features → Linear32 → Tanh → Linear1,
плюс фиксированная начальная оценка 4×entropy отдельного assay. Последний
линейный слой инициализируется нулями: детерминированный старт совпадает с
assay uncertainty, но обучение использует стохастический выбор действий.

Features: вероятность assay и её entropy, heuristic profile probability и её
entropy, доля неизвестных assay, доля уже наблюдённых отрицательных меток,
оставшийся бюджет, обратная стоимость, one-hot assay, heuristic certificate
gain. Структурные признаки молекул и скрытые исходы не входят в actor.
Любая action выбирается только из `valid_actions` текущего наблюдения.

REINFORCE, Adam lr0.001, gradient clip1, entropy bonus0.01, seed11, CPU2threads.
Host reward за запрос:

`Brier_before − Brier_after + 0.25 × Δaccuracy + 0.02 × Δcertificate_coverage`.

Host может использовать полные **train**-исходы для награды; actor видит только
public observation и уже запрошенные измерения. В оценке нет обновления весов.
Бюджет 600 эпизодов / 60 секунд: выполнены **600 эпизодов**, цикл обучения с
calibration-проверками занял около **3.39 секунды**; подготовка и validation replay
в это число не входят. Это небольшой actor, predictor не переобучается.

Сохранены фиксированные checkpoints 200/400/600. Выбор: минимальный final
calibration profile Brier, затем accuracy, coverage и более ранний checkpoint.
Выбран эпизод **600**; его calibration Brier **0.004394**, accuracy **99.6528%**.
Для uncertainty на тех же calibration-пулах Brier **0.004533**, accuracy такая же.
Эта небольшая calibration-прибавка не перенеслась на validation.

`actor.pt` и `selection.json` с hash/решением записаны **до чтения validation
private outcomes**. Не выполнялись повторный запуск, sweep, дообучение по
validation или выбор нового seed по результату.

## Результат на validation

При 12 запросах:

- Learned: accuracy **98.2143%**, profile Brier **0.017679**, логически
  подтверждено **27.2321%** профилей.
- Assay uncertainty: **98.6607% / 0.013688 / 31.6964%**.
- Frozen information: **98.6607% / 0.013937 / 21.8750%**.
- Profile information: **98.2143% / 0.017433 / 41.5179%**.
- Greedy certification: **97.3214% / 0.025773 / 45.5357%**.
- Fixed order: **90.1786% / 0.073438 / 53.1250%**.
- Random, среднее 20 повторов на пул: **91.6964% / 0.065585 / 20.3348%**.

Постоянный no-query профиль из TRAIN prevalence: accuracy **81.6964%**,
Brier **0.150216**. Это отдельный baseline, не модель с измерениями.

Learned ошибся на 4 из 224 профилей, uncertainty — на 3. Разница accuracy
−0.4464 п.п., описательный парный CI95 [−1.7857, +0.8929 п.п.]. Разница Brier
+0.003991, CI95 [−0.008561, +0.016651]. Coverage ниже на 4.4643 п.п., CI95
[−7.1429, −1.7857 п.п.]. Интервалы условны на фиксированных моделях и пулах;
они не учитывают всю историю разработки/поиска и не доказывают superiority.

По сравнению с random learned улучшает accuracy на 6.5179 п.п., но **лучший
простой baseline не побеждён**. На бюджетах 4 и 8 learned также точечно хуже
uncertainty; в отчёте сохранены все точки 0–12, а не только удобный бюджет.
Автоматической замены рабочей стратегии нет.

Суммарный inference размер **893285 = 892836 predictor + 449 actor**.
Называть весь pipeline моделью на 449 параметров неверно. Все исходы —
измеренные binary метки, не предсказанные учителем ground truth. Сертификат
логический, по запрошенным меткам; вероятность профиля по-прежнему использует
independent-assay heuristic. Цена измерения условная, не реальная цена лаборатории.

## Диагностика и следующий шаг

No-query Brier по этим пулам: train **0.058086**, calibration **0.098634**,
validation **0.140834**. Доля active-профилей: **14.92% / 10.42% / 18.30%**.
Это описательный сдвиг между конкретными выборками, не доказанная причина
неудачи. Возможные ограничения: in-sample train probabilities, узкие признаки
actor, шум стохастического обучения и выбор checkpoint по малой calibration.
Все эти объяснения требуют отдельной проверки.

Следующий обоснованный протокол:

1. Получить scaffold-OOF train probabilities для actor, сохраняя изоляцию
   calibration/validation. Заранее ограничить число predictor fits и CPU/GPU время.
2. На реально измеренных train-профилях построить counterfactual action-value
   targets: host может посчитать последствия допустимого запроса, actor по-прежнему
   получает только public features. Это новый supervised-пилот против шумного
   REINFORCE; никаких synthetic измерений и validation targets.
3. До запуска зафиксировать reward/primary metric и кандидаты checkpoint,
   включить исходную uncertainty policy как calibration-only fallback. Не добавлять
   этот fallback задним числом в текущий v1 и не выдавать его за выигрыш обучения.
4. Проверить перенос profile probability и assay dependencies отдельной моделью
   на train/calibration. Не считать, что ещё один scalar calibrator сам исправит
   качество выбора измерений.
5. Только после заморозки протокола определить независимое подтверждение;
   текущий validation уже многократно просмотрен, это development.

Текущий actor остаётся воспроизводимым экспериментальным baseline, не релизом
и не рекомендуемой заменой uncertainty. Каталог источников и registry моделей
не расширялись искусственно из-за нового отрицательного пилота.

## Использование

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m minimol.hub.panel_acquisition train \
  data/processed/tox21_panel_v1 \
  --predictor artifacts/tox21_followup_v2/ensemble3_raw \
  --reference artifacts/tox21_group_calibration_v3/benchmark_ensemble3_raw \
  --out artifacts/NEW_PANEL_ACTOR

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.panel_acquisition act \
  artifacts/tox21_acquisition_v1 \
  --observation artifacts/tox21_acquisition_v1/public_observation.json

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.panel_acquisition verify artifacts/tox21_acquisition_v1
```

`act` возвращает только `{candidate_id, assay}` для текущего публичного состояния.
Обучение не запрашивает новые лабораторные измерения и не вызывает внешние API.
Обычная команда `hub predict` явно отвергает actor: он выбирает действие,
а не заменяет predictor. Python trusted host не является adversarial sandbox.

Артефакты: `artifacts/tox21_acquisition_v1/` — actor, seal, train/calibration и
validation пулы с private outcomes, history, все episode curves, partition
diagnostic, public observation, CLI probe, report, tests и status receipt.
Все находятся в ignored local cache; условия LOCAL_USE не изменены.
Источник и веса не публиковались и не добавлялись в Git.

**68 тестов прошли**, Ruff прошёл; одно ранее известное предупреждение
Starlette/httpx. Проверены публичность features, недоступность незапрошенных
меток, telescoping reward, изменение actor weights, разделение split,
seal-before-validation, неизменность predictor, reload, все семь стратегий
и все query curves, отказ при изменённых файлах.
