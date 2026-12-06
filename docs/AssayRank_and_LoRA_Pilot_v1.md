# Продолжение серии: AssayRank и LoRA-пилот

Реализован и обучен новый supervised Rank для выбора молекул под комбинацию
трёх измеренных Tox21 assay-целей. Выполнено содержательное LoRA-обучение
локального Qwen0.5B на измеренном Ames. Ни один результат не объявляет
весь проект завершённым или доказывает превосходство над внешними работами.

## AssayRank: данные и контракт

Источник уже проверен: NIH Tox21 original training archive, SHA
`024a3ae2690bcd4a593e6e0b10b455470b9bcb1d8f299dd36f220a250181517b`.
Условия: [исходная атрибуция](../LICENSES/Tox21_Training_Panel_Attribution.md),LOCAL_USE.
Новые интернет-данные для Rank не загружались. Все ранее созданные TRAIN,
calibration и validation строки потаблично сверены с реконструкцией
архива. Использован собственный внутренний heldout; это не official Tox21 test.

Цели SR-ARE,SR-MMP,SR-p53. Только молекулы с тремя наблюдаемыми метками;
пропуск/конфликт не становится0.40заранее заданных запросов:20комбинаций весов
{-1,0,+1} с минимум двумя ненулевыми целями × отсутствие лимита/масса≤500Da.
Полезность = нормированная взвешенная сумма наблюдаемых assay-меток.
Это сформулированная пользователем функция для измеренных исходов,а не
экспериментально наблюдавшиеся предпочтения или клиническая безопасность.

Пулы до16кандидатов. Scaffold попадает в один pool и одну роль; группы
с более16молекулами исключены,а не нарезаны для увеличения числа независимых pools.
Повторы40запросов к одному pool не считаются40независимыми экспериментами.
Train1763молекулы/112pools/4480queries,validation309/20/800,test338/23/920.
Из TRAIN исключены270молекул из крупныхscaffold,validation18,test17;
scope ограничен этим complete-panel/poolcohort. Calibration не использована.

## Архитектура и оценка

Morgan1024→128LN/SiLU→64, затем query-conditioned head67→64→1.
144129параметров целиком;три seed11/29/47;фиксированный mean logits432387.
Listwise soft-target CE по измеренной полезности,temperature0.15;AdamW,
lr0.001,batch128,до60epochs/120секунд,earlystop15после20.
Структурная маска массы применяется до выбора. Если допустимых кандидатов нет,
возвращается abstain/option_index=-1. Нейросеть не обучает правила допустимости.
Никаких actor/REINFORCE,teacher labels или docking pseudo-truth.

Контроли обучены на тех же1763TRAINмолекулах:приор каждого assay и три
логистические модели Morgan1024,3075параметров вместе. Выбор checkpoint только
по validation regret. Допуск к test:средний seed-regret нижеTRAINprior.
Все scores сохранены до первого чтения test labels оценщиком; ingestionQC
самого архива видит исходные измерения всех ролей,это не физически слепой источник.

Test mean regret(меньше лучше):ensemble0.220109,prior0.236413,linear0.197464.
Optimal-choice rate:56.52%,55.87%,60.00%соответственно. Нарушений ограничений0;
на920test-запросах нет infeasible pools,поэтому abstention подтвержден отдельной
проверкой контракта,а не качеством test-abstention.
Bootstrap2000по23независимымpools:ensemble-minus-priorCI[-0.04420,+0.00726],
ensemble-minus-linearCI[-0.01014,+0.05707]. Убедительного выигрыша нет;
нейросеть уступает линейному варианту по точечной оценке. Все seed сохранены,
лучший по test не назначается default. Linear упакован как контроль/применимый
простой scorer,а не новая сложная архитектура.

Нативный API,общий Hub и typed agent operations поддерживают single/ensemble/linear.
Запись: candidates(1..16SMILES),weights(именно три assay),max_mw(nullили500).
Scores ранжируют предложенные варианты и не являются вероятностью лабораторного успеха.
Линейный inference-package не требует TRAINдиректории;LOCAL_USE остаётся в силе.
Артефакты `artifacts/assay_rank_v1/`,протокол
`configs/research/assay_rank_protocol_v1.json`.

## LoRA: реальное обучение и границы результата

База Qwen/Qwen2.5-0.5B,revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`из существующего локального кеша.
494032768параметров базы,540672обучаемых LoRA,r8,q_proj/v_proj;
полная модель494573440параметров,а не «модель на540тыс».
Base/config/tokenizer/safetensors SHA проверены,trust_remote_code=false,
загрузок новых весов нет. Лицензия базы и данные рассмотрены отдельно:
[Qwen LOCAL_USE review](../LICENSES/Qwen25_Local_SFT_Pilot_Review.md).

Ames TRAIN256hash-выбранных примеров из5076,128developmentиз726,
исходные scaffold-группы раздельны. Ни test,ни rationale,ни teacher-labels.
160optimizersteps,batch2,lr0.0002,лимит180секунд,GPU0,лимит35%памяти.
Legacy sampler:320предъявлений,192уникальных TRAINпримера из256,а не160epochs
и не обучение на всём Ames. Completion-only loss,без усечения контекста;
максимальная TRAINдлина261токен. Native reload logits maxerror0.
Train-probe NLL2.07170→0.90856 не является метрикой биологического качества.

Первое сравнение128base/adapter greedy32tokens с legacy-generation дало
0валидныхJSONу обоих. Наблюдение у адаптера:сначала корректныйJSON,потом
продолжение текста. Дополнительно найдено несоответствие EOS:в native chat template конец assistant — token151645
`<|im_end|>`,а базовый EOS —151643`<|endoftext|>`.
Новый `research_llm_pilot.py` задаёт оба native stop IDs после проверки template.
Это завершение реплики,не извлечение JSON/repair/повтор генерации до успеха.
Legacy runtime/веса/первоначальные отрицательные оценки сохранены неизменными.
Повторная диагностика выполняется для обоих вариантов с одинаковой остановкой,
на тех же128development prompts;это не новое независимое подтверждение.

Новые llm.pilot.train/verify/generate явно требуют device,проверяют совпадение
с saved configuration и открывают только GPU0. Старые llm.* операции сохранены.
QLoRA/DDP/VLM этим не реализованы.

## Что остаётся

Для Rank нужны больше измеренных целей,неполные панели и независимые study,
сильные контроли и перенос на новые query-контексты. Нельзя тюнить текущий test.
Для LLM сначала требуется положительная task-quality оценка против priors/ML,
а не только формат/NLL;сложный biological reasoning не подтверждён.
RetroRank ещё требует reviewed environment/tool visibility и route verifier;
VLM — конкретные reviewed image/measurement pairs и отдельный backend.
Свежий RNA transfer,ADMET original-test audit и Edit/lenti confirmations
сохранены в очереди `configs/research/bio_next_stage_v10.json`.
Публичная публикация данных/весов не выполняется автоматически.


## Итог LoRA-диагностики

Исправленная native turn-stop диагностика также дала0/128валидных свободных
ответов:одного правильного stop token недостаточно,модель должна его сгенерировать.
Это не решило качество свободной генерации;старый неуспех не удалён иJSONне вырезался.
НоваяEOS-логика верна для documented template,но не превращает этот пилот
в надёжный генератор.

Отдельно реализован `llm.pilot.classify` / `research_llm_binary.py`:
суммарный teacher-forced loglikelihood двух полных native assistant completions
`{"prediction":0.0}` и `{"prediction":1.0}`,включая конец реплики;
нормировка только по этому набору ответов. Метки validation при расчёте scores
не читаются. Это вторичный классификационный режим,не repair свободной генерации,
не калиброванная вероятность биологического исхода и не новое независимое исследование.
План/код зафиксированы до этой диагностики,обучение не повторялось.

На тех же128development случаях:baseAUROC0.451999/AUPRC0.557237/Brier0.249877;
LoRAAUROC0.639929/AUPRC0.702665/Brier0.236431;TRAINpriorAUROC0.5/Brier0.244629.
AccuracyLoRA0.6015625=TRAINprioraccuracy,поэтому одногоaccuracyнедостаточно.
Есть положительный point-estimate результат бинарной адаптации,но не подтверждённая
полезность на независимом test/других assay и не надёжная свободная генерация.
Полные receipts: `artifacts/research_sft_pilot_v2/{quality_summary_v3.json,binary_quality_v1.json}`.

NativeRank CPU/GPUvalidation≤1e-5;API-предсказания920testqueries:
maxscoreerror6.36e-7,расхождений выбора0длянейросетевогоансамбля и линейногоscorer.
Abstention и ограничения проверены нативно и через agent/Hub.
