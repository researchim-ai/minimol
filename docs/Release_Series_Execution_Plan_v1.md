# Первый релиз Minimol: три эксперта и воспроизводимая исследовательская среда

Цель — небольшой набор полезных моделей с открываемыми весами,ясными задачами,
происхождением данных и проверяемым inference. Громкость релиза должна опираться
на измеренные свойства,а не число записей в реестре или обещание победить всё.
Текущие модели остаются research candidates;готового широкого SOTA-релиза нет.

## Состав первого пакета

1. **Minimol-Solv** — растворимость в рамках явно описанного endpoint.
   Основной источник:AqSolDB,author deposit CC0,TDC-curation CC BY4.0.
   Текущая66k-сеть уступает ExtraTrees;нужны более сильные собственные модели.
   Начальный размер0.3–1.5Mпараметров;ансамбль отдельно,с полным размером всех весов.

2. **Minimol-BBB** — новая модель классификации BBB+/- на авторском B3DB CC0.
   Начать с0.3–1.5M,веса с нуля на новом источнике. Не использовать старые
   BBB-веса/labels с неуточнённой цепочкой прав как скрытый pretraining source.
   logBB regression возможен отдельной головой с собственной метрикой и scope.

3. **Minimol-GB1** — узкий protein-fitness expert для конкретного измеренного
   assay,а не универсальная protein model. Уже есть19k-модели и фиксированный
   ансамбль;перед релизом нужны точный per-assay rights review,сильные matched
   controls и переносимый пакет. Не увеличивать модель ради круглого числа.
   Любое расширение ProteinGym —по отдельным проверенным assays.

Первые два эксперта —приоритет обучения. GB1 —приоритет подтверждения и упаковки.
Ценность общей среды:агент может найти источник,проверить права и data identity,
зафиксировать эксперимент,обучить,сравнить и воспроизвести inference через один API.

## Датасеты и допустимый scope

**AqSolDB.** Авторский [Dataverse deposit](https://doi.org/10.7910/DVN/OVHAW8)
сCC0 и существующая закреплённая TDC-версия сCCBY4.
Использовать для Solv;preserve9982source rows и invalid handling.
Старый test уже оценён;повтор не становится независимой проверкой.

**B3DB.** [Авторский репозиторий](https://github.com/theochem/B3DB),явный CC0 для
данных. Новый источник уже получен с commit/file pins;см.review и аудит ниже.
Не использовать сторонние mirrors как доказательство версии или независимости.

**ProteinGym selected assays / GB1 original experiment.**
[ProteinGym](https://github.com/OATML-Markslab/ProteinGym) и
[Wu2016](https://doi.org/10.7554/eLife.16965).
Существующий narrow review:LICENSES/ProteinGym_GB1_Review.md.
Различать code/distribution license и условия исходного экспериментального
материала. GB1 processed labels не являются универсальным binding/clinical truth.
Полный набор ProteinGym не считается blanket-cleared по лицензии code repo.

**CYP endpoints TDC.** Шесть наборов с явным publisher CC BY4.0 declaration
подходят для следующих binary experts. Уже есть шесть фиксированных development
references;это не новые independently evaluated release models.
Точные источники/границы:LICENSES/TDC_ADMET_Endpoint_Review_v1.md.

**BloodMNIST / другие MedMNIST subsets.**
[MedMNIST](https://medmnist.com/) объявляет CC BY4.0 для BloodMNIST;DermaMNIST имеет
NC-ограничение и в unrestricted release shortlist не входит. Следующий этап:
компактный image classifier с честным контекстом,не generative/open-vocabulary VLM.
Старый BloodMNIST test уже оценён,donor independence неизвестна;нельзя заявить
независимость пациентов или сравнивать changed validation как неизменённую official.

**RetroEnv-Curated / PaRoutes2.0.**
[Curated](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated) и
[PaRoutes deposit](https://zenodo.org/records/7341155) объявляют CC BY4.0.
Подходят для следующего route-ranking/search expert после улучшения TRAIN coverage
и новой оценки с равными бюджетами. Это computational route validity,не измеренная
синтетическая осуществимость или yield. Software/verifier licenses отдельно.
Текущий RetroRank не имеет подтверждённого выигрыша закрытия маршрутов над stock.

**Polaris Biogen ADME-Fang-v1 —дополнительный источник после адаптера.**
[Конкретная curated dataset page](https://polarishub.io/datasets/biogen/adme-fang-v1)
явно указывает CC BY4.0 и шесть measured endpoints. Data page сообщает3521datapoints
и3516послеcuration;не смешивать эти величины. Solubility там logµg/mL приpH6.8,
а остальные endpoints имеют собственные units/species/assay. Нельзя просто долить
их как тот же target AqSolDB. Нужно freeze dataset checksum,assay contract и
overlap до приобретения/обучения. MIT upstream software не заменяет dataset grant.

**ChEMBL —источник расширения с ShareAlike review.**
[Условия ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/about)
CC BY-SA3.0 требуют attribution и учёта ShareAlike для соответствующих адаптаций.
Выбирать конкретные assays/units/relations;не объединять Kd,Ki,IC50 в одну
цифру. До точной provenance-привязки не считать этим автоматически исправленными
права старых Lipo/Microsome или broad binding models.

## Уже выполненная подготовка B3DB

Закреплён commit75dab1cc607bb7a03f3de5c576cffd223e767844,пять файлов,3090724байта.
Сверены Git blob SHA1/размеры и сохранены SHA256. Кода/весов авторов нет.
Аудит читает только SMILES/reference/group,численные и categorical targets не
декодируются. Training,split selection и scoring новых моделей не выполнялись.

Из7807classification rows валидных canonical identities7805:две структуры
не разбираются текущим RDKit(5043,7737). Из них1665совпадают с любым из
прежних BBB TRAIN/validation/test;6140новые exact identities;2058одновременно
новые и без совпадения непустого scaffold с прежним набором.

External175:10exact overlaps со старым BBB,11с основнойB3DBclassification,
68новых exact+nonempty-scaffold contexts относительно старогоBBB.
Regression1058:282overlaps со старымBBB,488новых exact+scaffold contexts.
Classification/regression имеют1025совпадающих canonical identities.
Это основания для нового протокола,а не доказательство независимой когорты.

Отчёт:`artifacts/release_candidates_v1/b3db_audit_agent_run/audit.json`.
Новые операции:b3db.source.fetch/audit/verify. Catalog entry metadata_only:
до adapter/split QC generic point-target training не разрешено.

## Ближайшие шаги агента

1. Закрепить B3DB endpoint schema,invalid policy и трактовку references.
   Не путатьconfidence group с experimental study ID. Для classification/logBB
   использовать единый molecule/family split:метки одной молекулы нельзя
   разнести между TRAIN одной головы и test другой.
2. Отдельно определить старые consumed cohorts и eligibility новой evaluation.
   Проверить exact/scaffold/similarity/source overlap,класс-баланс и достаточность
   размеров по заранее заданному правилу. External175 не считается автоматически
   независимым test. При недостатке данных не обещать independent superiority.
3. Зафиксировать bounded TRAIN/validation screen двух семейств:count-fingerprint+
   descriptors MLP и stereo/bond-aware message-passing+descriptor readout.
   Размеры около0.3M и1M;до1.5M только внутри заранее заданного бюджета.
   Это проверяемые гипотезы улучшения,не гарантированный рецепт победы.
4. Первичный screen не более8fits/30минут GPU0 суммарного fit-time;
   одинаковые данные,число trials и правила выбора. Batch выбрать по TRAIN
   throughput profile,учитывая,что большой batch меняет число optimizer updates.
   Кандидатов отбирать только на development;подтверждать три заранее заданных seed.
5. Контроли:ECFP/count-fingerprint+Ridge/Logistic,ExtraTrees и matched compact
   graph model. Не называть корреляцию,MAE,AUPRC и Brier взаимозаменяемыми.
6. После freeze weights —одна отложенная оценка,cluster CIs и CPU throughput/
   latency/p50/p95 на одинаковых batch1/32/256,model bytes,peak RAM,dependency size.
   Выбирать single expert;ensemble остаётся отдельной конфигурацией с честным размером.
7. Release candidate допускается по одному заранее объявленному маршруту:
   подтверждённый primary gain либо заранее заданная noninferiority margin с
   измеренным ресурсным выигрышем. Margins и условия измерений фиксировать до test.
   Универсальных margin/5×speed гарантий этот план не устанавливает.
8. Собрать чистые inference-only packages,model/data cards,source attribution,
   поддерживаемые входы,invalid/OOD поведение,тесты внеworkspace и release manifest.
   Для prediction intervals показывать empirical coverage и ограничения,не
   обещать калибровку при произвольном distribution shift.

## Границы первого релиза

Не включать в headline до улучшения/уточнения:held-rights BBB/Lipo/Microsome
старых источников,широкий Bind/Precision,SOTA по всем22TDC endpoints,
генеративные bioLLM/VLM и лабораторную feasibility. Существующие отрицательные
результаты сохраняются как research evidence,без переименования в победы.
RNA/Reg/CDS и прочие направления остаются в общей программе после отдельной
независимой проверки и source-specific rights review.

Публикация не выполнена автоматически. Новый план —основание для реализации и
оценки кандидатов,не утверждение,что три релизные модели уже готовы.
