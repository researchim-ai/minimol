# Следующее продолжение — 17 ноября 2026

Текущий приоритет и уже запущенная Reg3×3 серия: [реальные данные и независимая оценка](Reg_Real_Data_Priority.md).

Текущая точка после [восстановления](Execution_2026_11_17.md) и
[array-пайплайна Reg](Reg_Array_Training.md). Живые статусы брать из journals и
`inspect_training.py`; сведения ниже относятся к моменту проверки.

## Decision: обучение закончено, проверки продолжаются

`decision_compositions_recovery_v1` завершил2112updates; выбран checkpoint2000
по completion loss. С учётом исходного прерывания training elapsed6236.38s,
то есть внутри2h cap. Source/config/data hashes и training metadata receipts
проверены. Сейчас идут robustness checks; затем SDK/API smoke и окончательный
`quality/latest.json`. Старый PENDING исходного stage не является текущим отчётом.

Development: choice85.55%,boolean99.61%,ordinal100%. Primary choice Brier0.191139
против0.811333 semantic-prior baseline: относительное снижение76.44%, paired
Brier delta−0.620194,95%group-bootstrap CI[-0.663644,-0.573563],256groups.
Это single-seed synthetic development, не test и не biological quality.

Известный провал prospective gate:8constraint violations из256choice questions,
3.125% при cap1%. Поэтому primary improvement не допускает автоматический
multi-seed confirmation/релиз. До конца workflow официальный отчёт может оставаться
PENDING; известный провал ограничений при этом уже сохраняется.

Добавлены `composition_failures.py` и `diagnose_composition_failures.py`.
`choice_failures_v1.json` разбирает37ошибок выбора:8constraint violations,
12false_none,17eligible_but_suboptimal. Причины нарушений — cost/minimum activity
в mask7 и toxicity в mask8. Это diagnostics, не изменение scorer или quality gates.

## Подготовлен следующий train-only curriculum

`artifacts/decision_choice_curriculum_v1`:7697дополнительных choice-вопросов
из2184исходных training groups. Меняется ровно одна активная numeric policy
boundary:toxicity_limit/cost_limit/minimum_activity. Ответ обязан измениться по
независимому solver. Evidence values, entity/group identities, rule mask и options
не меняются. Hash-сортировка вариантов не использует development prediction IDs.
Ни один development/calibration state не становится train-вопросом.

Исходный public file сохранён byte-for-byte как prefix, включая eval records;
новые вопросы дописаны только с split=train. Dev/test conjunction masks не
появляются в train. В test labels builder/preflight не заглядывали. Родительское
разделение underlying evidence сохраняется, потому что candidate evidence не
изменяется. Это development-motivated training proposal, не новая независимая
оценка; не объявлять будущий выигрыш на том же dev независимым подтверждением.

Builder: `prepare_choice_curriculum.py`; audit проверяет allowlist mutations,
train-only происхождение, evidence/rule invariants и формальную метку.
Preflight:43025public questions, max521tokens, context640 PASS без truncation.
**Обучение на curriculum не начато.** Сначала закончить существующую цепочку,
прочитать robustness/error patterns и честно учесть оставшийся Decision screen
budget. Не брать confirmation budget как разрешение обходить провал screen.
Дополнительные questions не проходят исходный fixed11-variants-per-group audit
по определению: для них используется отдельный counterfactual audit, а родитель
проверяется исходным audit до генерации.

## Reg: старый профиль не прошёл, проверяется следующая гипотеза

`reg_array_confirmation_v1` profile закончил2epochs, но не прошёл admission:
611.89s trainer/615.76s job при cap300s. Brier и predictions совпали с исходным
двухэпохным профилем; реального ускорения fit нет. Общий job стал короче благодаря
кэшу, однако этого недостаточно. Новые9длинных runs не запускались.

Phase times нового профиля:fit571.40s,predict37.05s,calibration2.59s.
Отрицательный профиль и frozen receipts сохранены; пороги не менялись.

В train511349 из534372sequences имеют длину200. При random batch128 даже
немного коротких примеров почти всегда включает дорогой masked-normalization
путь для всего batch. Добавлен `RegLengthBatchSampler`: отдельные full-length
и variable-length pools, shuffled items и shuffled batches, каждый объект ровно
один раз за epoch, никаких dropped/duplicated examples. На реальных lengths:
4175batches/epoch,95.69%полностью без padding, все534372объекта сохранены.

Новый engine `reg_recipe_engine.py` допускает loader injection; length runner
`train_reg_length.py` сохраняет прежние models/loss/calibration. Замороженные
старые trainers не редактировались ради сохранения их receipts/provenance.
Порядок обучения меняется: требуются fresh matched seeds для всех трёх recipes,
нельзя объявлять это exact resume прежней random-order серии.

CPU tests подтверждают sampler coverage/seed restore и bit-exact2epoch против
1epoch+resume для каждого из трёх grouped recipes. Фактическое GPU ускорение пока
не доказано. `artifacts/reg_runtime_v1` — короткий engineering comparison random
vs grouped с kernel profiler. Ждёт свободную GPU1 максимум900s; после освобождения
работает максимум240s. При появлении чужого compute process прекращает свой
profile; чужие jobs не останавливает. GPU1 при последней проверке занята другим
проектом. Очередь не считать уже идущим обучением.

Original Reg8h cap сохранён. Старые stages/cache потратили1710.42s; новый profile
резервирует1200s полного wall time, включая ожидание. После reservation остаются
25889.58s. Старый historical6h allowance не снят. Если profiling deadline истечёт,
сохранить failure и не перезапускать ожидание без нового явно учтённого плана.

## Что делать агенту дальше

1. Прочитать Decision `quality/latest.json` после завершения, проверить receipts
   и SDK/API parity. Сохранить failures каждого rule mask/robustness perturbation.
   При constraints3.125% никакого PASS/release независимо от хорошего Brier.
2. Проверить `reg_runtime_v1/runtime.json` или terminal journal. Если карты так и
   нет — не запускать конкурирующий train. Если profile прошёл, выбрать метод по
   engineering throughput, затем отдельный2epoch grouped profile с неизменным
   cap300s/<20GiB и прогнозом всей3×3 серии в остатке исходного8h budget.
3. Только после PASS engineering+budget gates запускать все свежие Reg seeds;
   сравнение методов делается на одинаковом sampler/budget, не с историческими
   random-order checkpoints. Reporter и independent-evaluation gate прежние.
4. Curriculum Decision сначала требует prospective recipe и отдельного remaining
   compute ledger; исходные eval/closed-test границы сохранять. Не обещать, что
   больше вопросов устранит нарушения: это проверяемая гипотеза следующего опыта.

Проверки после изменений:250passed,1slow deselected; Ruff/diff checks.
Новых downloads, commits, push, weight/data publication не было. Generated caches,
диагностика и curriculum остаются под игнорируемыми artifacts/data directories.
