# Единый research kit: Solv, BBB, GB1 и RNA

6 декабря2026. По очереди после RNA-storage:новые cell-source headers снова
NETWORK_TIMEOUT/0байт. Вместо ожидания выполнена интеграция готовых экспертов.
Новых fit,подбора или чтения test-меток нет. Предыдущий пятиконфигурационный
kit и исходные inference-модули/веса не изменены.

## Что можно использовать

Новый локальный архив:
`artifacts/research_kit_v2/build_agent_run/release/minimol-research-kit-v2.tar.gz`.
Размер12214727bytes,примерно12.2MB. SHA256:
`4abb765adba02611bd8b38e2e9916fd456cc1b286e1cb37c2f7af4b9816a706f`.

**9конфигураций /4задачи /7каталогов payload**,не9новых моделей:

- `solv-single`, `solv-ensemble`:водная растворимость в прежнем endpoint scope.
- `bbb-single`:отдельные BBB probability/logBB выходы в исходном контракте.
- `gb1-single`, `gb1-ensemble`:точный Wu2016 четырёхсайтовый GB1assay.
- `rna-fp32-single`, `rna-fp32-ensemble`:MRL дляHEK293T/eGFP/unmodifiedU/random-end25/50nt.
- `rna-fp16-single`, `rna-fp16-ensemble`:та жеRNAархитектура с проверенным FP16хранением.

Четыре RNAпрофиля используют два общих payload-каталога. Single активирует
толькоfixed11/37153parameters;ensemble —11/29/47/111459parameters. Хранятся
три seed в каждом из двух форматов,это указано в metadata. Между задачами,
разными форматами или клетками предсказания не усредняются.

## Установка и единый интерфейс

В распакованном каталоге:

```bash
pip install './runtime/minimol-0.1.0-py3-none-any.whl[chem]'
minimol-predict-v2 . --profile solv-single --input examples/molecule.json
minimol-predict-v2 . --profile gb1-single --input examples/gb1.json
minimol-predict-v2 . --profile rna-fp32-single --input examples/rna.json
minimol-predict-v2 . --profile rna-fp16-ensemble --input examples/rna.json
```

Standalone старые bundles и новые RNA тоже поддержаны:
`minimol-predict-v2 BUNDLE --input INPUT.json`;для standaloneRNA `--single`
фиксирует11. При `--profile` нельзя одновременно переопределять `--single`.
JSONoutput включаетprofile/числоактивныхпараметров и исходные typedrecords.
API:`from minimol.runtime_v2 import load_profile`;затем
`model=load_profile(KIT,"rna-fp32-single")`;`model.predict(payload)`.

SMILES,GB1records и RNAcontext+sequences сохраняют разные схемы. Другие RNA
клетки/chemistry,изменённые GB1assay и неизвестные manifests отвергаются.
Q8/mixed не добавлены как принятые форматы. Examples — иллюстративные входы,
не измерения и не экспериментально оптимизированные конструкции.

Агенту доступны `runtime.v2.predict`, `release.kit.v2.build`,
`release.kit.v2.verify`, `release.kit.v2.installed.check`. Первый принимает
`bundle=KIT`, `profile=ID`, `input=JSON`,как и consoleAPI.
Проверены реальные tool-запуски RNA-single и Solv-single.

## Что проверено

Builder проверяет прежний kit,пины source bundles/docs/wheel и точные записи
Apache2политик для семи payload. RNAисточники могут содержать только восемь
inference-файлов;посторонний файл/ссылку нельзя незаметно скопировать в архив.
Дополнительные документы только reviewedMarkdown изdocs/LICENSES.
Все файлы архива сверены поимённо и побайтово с directorymanifest.
Verifier загружает все девять профилей и выполняет smokeпредсказания.

Установленный wheel:отдельный venv,неeditable,безnetworkinstall/новогоresolver.
Зависимости явно переиспользованы из existing environment. Проверяется импорт
из новой установки;audithook блокирует открытия исходного checkout/data,кроме
явно shared dependency directories. Все9consoleCLI и PythonAPI запущены на
отдельной копии kit. Максимальная разностьпредсказаний — **0.0 для каждого профиля**.
Это техническая проверка на examples,не новый биологический benchmark.
Не заявлена совместимость со всемиOS/CPU/Python или freshdependencyresolution.

В архиве код/wheel,ownweights,нормализаторы,карточки,нотисы,метаданные и examples.
Нет TRAIN/VAL/testтаблиц,rawархивов,optimizerstates,controlpickle/authorweights.
BBBnormalization.npz — нормализатор,не тренировочная таблица.
`KIT_WEIGHT_LICENSES.json` связывает exactown tensorSHA с выбранными policyentries;
старые notices сохранены,дляRNA есть отдельное дополнение. Это не blanket
разрешение на другие исторические веса/данные. Публичной загрузки не было.

## Научный статус и дальнейший план

Solv/GB1 имеют прежние scopedarchivegains;BBBsuperiority не подтверждена.
RNAFP32:reservedN50MAEgain2.918% vs нашlocalreference,N25tie,90vs30epochs,
неpublishedauthorweights/independentlab/SOTA. FP16 имеет только VALprecision
acceptance;точные FP32testметрики ему автоматически не приписываются.
Упаковка не добавляет новых доказательств качества и не закрывает остальные
15domain-линии проекта;это четыре конкретные inferenceзадачи.

Следующая очередь `configs/research/bio_next_stage_v34.json`,releaseprogramv8:

Непосредственный независимый шаг — binary training/assessmentcontract для шести
reviewedCYPзадач;имеющиеся developmentlogistic baselines не закрывают canonical
test. Не тратить каждый следующий ход на тот же неизменившийся RNAtimeout.

1. Новый RNAcell/leaderконтекст:получить источник,проверить настоящиеUTRIDs,
   replicate/readQC и overlap;до численных меток зафиксировать все6FP32моделей.
   Последний ограниченный запрос остаётся NETWORK_TIMEOUT;не делать бесконечные retries.
2. Для дальнейших ADMET/binding/protein/cell задач выбрать measuredcohort с
   проверенными source-rights и entity-aware split;15TDCholds не сняты.
   Не выдавать новые split старого test за независимые данные.
3. Развивать реальные LLM/VLM adaptationtasks по их отдельным измеряемым
   контрактам;готовность четырёх экспертов не означает готовность всех моделей.
4. Публичное размещение отдельно;исторический `:memory:.ses` в Git всё ещё
   требует решения перед публичным push. Текущий staged deletion не чистит history.

Evidence: `artifacts/research_kit_v2/build_agent_run/release/report.json`,
`verify_agent_run/verification/report.json`, `installed_agent_run/acceptance.json`,
`agent_predict_rna-fp32-single/report.json`, `agent_predict_solv-single/report.json`.
Первичные RNAкачество/precisionдоказательства сохранены в прежних документах;
сборка не меняет веса и численные результаты. Никакого actor/REINFORCE.
