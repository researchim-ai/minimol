# После BigSol context adapter и installed-runtime проверки

Program:`configs/research/release_series_v7.json`;queue:
`configs/research/bio_next_stage_v25.json`.

Выполнено:

- BigSolDB2.2:три verifiedsourcefiles,condition/provenance-preserving adapter,
  metadata joins,chemical-family split,quarantine,input/target QA и AqSol overlap.
- Первый фиксированный Ridge на TRAIN/VAL:хужеTRAINmedian,отрицательный baseline
  сохранён;holdout6465для model metrics остаётся закрытым.
- Portableinstalled inference дляSolv/GB1/BBB и отдельный wheel без raw/weights.
- Проверен installed scenario source-verify→prepare→train→predict в отдельной
  рабочей директории;binarydependencies reused,не freshresolver certification.
- Локальный research-kit archive сApache-2.0собственными весами,cards,examples
  и wheel;publicuploadне выполнен.

Подробности:[BigSol context](BigSol_Context_Workflow_v1.md),
[installed runtime/kit](Installed_Runtime_and_Research_Kit_v1.md).

Следующий научный блок — boundedSolv-Context development,предзаданные модели/
сильные controls,основная MAEвlog-mole-fraction units и family-aware secondary
metrics. Для model selection только TRAIN/VAL;holdout открыть один раз после
freeze. Не смешиватьсAqSolDB mol/L и не считать этот split publication-independent.

Далее:совместимые independent sources длястарыхSolv/GB1claims,BBBexternal
eligibility/classQC,следующиеCYP/image/retroexperts. Apache-2.0defaultвыбран,
15TDCholdsостаются. Выполненный инженерный этап не закрывает будущие научные
задачи и не подтверждает качество нового contextbaseline.
