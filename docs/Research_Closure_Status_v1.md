# Закрытие текущего этапа серии: код, обучение и границы доказательств

## Выполнено

**Solv:** собственный381 634parameter expert и fixed1 144 902ensemble,
чистый connectivity TRAIN contract,сильные matched references,
archived-cohort primary MAE gain,переносимые пакеты и profiles.
Отчёт:[Solv](Solv_Compact_Candidates_v1.md).

**GB1:** новый19 073parameter rank recipe и fixed57 219ensemble,
8screenfits+thirdseed,Spearman gain против сильногоHGB на consumed archive,
проверенный inference. Отчёт:[GB1 Rank](GB1_Rank_Recipe_v1.md).
Старый отрицательный GB1 candidate не удалён и не переименован задним числом.

**BBB:** собственная1.175Mмодель,primary AUROC gain не подтверждён.
Выполнена отдельная validation-only5fold calibration по химическим families:
Brier0.1012727→0.1011368,разница-0.0001359. Это небольшой crossfit gain,
не independent assessment;VAL ранее использовалась для model selection.
FullVAL Platt slope0.676795/intercept-0.134523;2learned scalars.
Deployment не менялся. API `research_bbb_calibration.predict(base_bundle,
calibration_artifact,records)` сохраняет invalid/logBB поведение base model.
Состояние и folds: `artifacts/bbb_calibration_v1/`.

**BBB external175:** outcome-free audit всех shared CID/connectivity/scaffold
families.65rows/53families структурно подходят по строгому правилу относительно
старого BBB и consumed B3DB TRAIN/VAL/holdout:exact/connectivity/scaffold unseen,
Morgan2048Tanimoto<0.8 для каждого члена семейства. Метки external не
декодировались,баланс классов неизвестен,source references пересекаются.
Это **не independent lab cohort** и не65доказанных дополнительных test labels.
Evidence `artifacts/b3db_external_eligibility_v1/report.json`.

**Расширение Solv:** metadata официальных records:
[BigSolDB2.0](https://zenodo.org/records/15094979),
[BigSolDB2.2](https://zenodo.org/records/22648301),
[SolProp1.2](https://zenodo.org/records/5970538).
Все три record declaration CC BY4.0,JSON checksum сохранены;data files не
скачивались,их MD5 только объявлены издателем,не verified content hashes.
Каталог помечает их metadata_only/REVIEW_REQUIRED,не training-ready tables.

BigSolDB2.2 отдельно указывает,что recalculated mol/L относится к литру
**чистого растворителя**,а не раствора;в концентрированном случае это другой
target. Учитывать solvent,temperature,solid form и метод. SolProp ограничен
neutral solutes/solvents,aqueous298K subset требуетREADME и source/overlap audit.
Не объединять эти строки с AqSolDB как один уже проверенный endpoint.
Evidence `artifacts/solubility_source_candidates_v1/report.json`.

**Local preview v2:** пять inference configurations трёх экспертов,с новым GB1
вместо старого default. Только allowlisted weights/normalization/manifests/cards,
никаких TRAIN tables/raw/controlpickle/optimizer. Это локальный review package,
не публичный релиз и не выбор weight license. Старый previewv1 сохранён.

## Что нельзя честно отметить завершённым

1. Независимые новые biological cohorts для громких generalization claims:
   нынешние Solv/GB1/BBB tests consumed,externalBBB source independence нет.
   Нужно freeze eligibility/assay/units и контроль overlap до оценки новых labels.
2. Endpoint-compatible adapter новых solubility datasets. Review/metadata есть,
   но измерения/условия/пересечения ещё не проверены;правильнее отдельный
   condition-dependentSolvexpert,чем скрыто менять target существующей модели.
3. Публичная лицензия собственных весов и публикация:пакеты/notices готовы для
   решения,но license preference и upload не выполнялись автоматически.
4. Другие CYP/image/retro/LLM/VLM направления имеют отдельные открытые задачи,
   а не становятся готовыми из-за завершения этих трёх экспертов.

Не требуется actor/REINFORCE;15TDCholds не сняты. Малые payload bytes не равны
полной serving RAM или dependency footprint. Все raw/weights/results ignoredGit.
