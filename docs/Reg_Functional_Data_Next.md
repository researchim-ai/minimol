# Следующий шаг для качества Reg: измеренные данные и адресная проверка readout

Дата: 2026-11-23. Статус: исследование и протокол; новое обучение не запущено.

## Что известно из завершённых опытов

- Лучшая собственная модель с завершённым общим test: ExpandedReg,
  1 762 671 параметр, MAE 0.3706160079. Published Malinois: 4 107 183 параметра,
  MAE 0.3454403068. Чтобы сравняться, требуется снизить нашу test MAE примерно
  на 6.79%. Нельзя подставлять в это сравнение validation или старый inner dev.
- Три заранее заданных однофакторных HPO-прогона закончены. Лучший full-validation
  результат 0.4085692769 вместо 0.4091935961: около 0.153% улучшения, ниже
  установленного порога 0.5%. Confirmation/test не запускались. Это не поиск
  всех сочетаний гиперпараметров и не доказательство архитектурного потолка.
- Предыдущие spatial low-rank, common/contrast и author-recipe опыты не превзошли
  ExpandedReg. Совпадение реализации author loss проверено; в циклическом LR
  найден пропущенный хороший checkpoint, но даже cooldown не обошёл ExpandedReg.
- Уже обученная lentiMPRA ContextRegressor — отдельная ветка. Её результат
  не означает, что ExpandedReg уже получила пользу от этих данных.

Источники чисел: `artifacts/reg_expanded_v1/comparison.json`,
`artifacts/expanded_hpo_v1/selection.json`, соответствующие отчёты прошлых опытов.

## Почему приоритет — функциональные данные

Проверка существующей подготовленной lentiMPRA train:
310 169 физических измерений; 144 902 уникальные DNA с отождествлением reverse
complement; 144 827 из них отсутствуют в Gosai train. Число измерений нельзя
выдавать за число независимых последовательностей. По клеткам физических строк:
K562 165 738; HepG2 106 030; WTC11 38 401. Совпадение DNA до RC здесь служит
только дедупликации/контролю пересечений, не обосновывает равенство RC-меток.

Аудит: `artifacts/reg_next_strategy_v1/auxiliary_data_audit.json`.
SHA256 подготовленного parquet пересчитан и совпал с manifest:
`bd0067efd164b07c190329700e1859d36a44575144cc9c93a1a4e84356481c11`.
Gosai held-out activity не читалась. В auxiliary train нет chr7/13/19/21/X;
предыдущий exact/RC guard по метаданным Gosai held-out не обнаружил совпадений.
Это не доказательство отсутствия всякой эволюционной похожести последовательностей.

Исследовательская опора, а не обещание победы:

1. Reddy et al., обновлённый препринт 2024,
   [Strategies for effectively modelling promoter-driven gene expression using transfer learning](https://pubmed.ncbi.nlm.nih.gov/36909524/):
   перенос с релевантных задач особенно полезен при нехватке данных; в большой
   выборке авторы сообщают более скромный выигрыш, до 2%. Старое утверждение
   версии 2023 о 6–12% нельзя переносить на наш большой Gosai benchmark.
2. Tang et al., Genome Biology 2025,
   [Evaluating the representational power of pre-trained DNA language models for regulatory genomics](https://doi.org/10.1186/s13059-025-03674-8):
   generic DNA-language-model representations не дают универсального преимущества
   над обученными под задачу CNN. Fine-tuning может помочь; это не аргумент
   против всех foundation models и не прямой результат на нашем протоколе.

## Опыт F1: joint functional learning без увеличения deploy-модели

Гипотеза: реальные измерения другого MPRA улучшают общий детектор мотивов и их
сочетаний, а отдельные assay/cell головы предотвращают смешение несовместимых целей.

1. Создать новые versioned learner/config/test; не менять замороженные ancestor
   sources. Проверить receipts завершённого HPO, SHA исходной EMA-модели,
   prepared-data SHA и группировки. Исходная модель обеих ветвей — один и тот же
   `artifacts/expanded_hpo_v1/trials/backbone_lr/trial_ema.pt`.
2. Ветвь A: продолжение Gosai-only. Ветвь B: те же Gosai batches/число primary
   updates и общий encoder ExpandedReg плюс три отдельные lentiMPRA головы.
   Не объединять K562 разных assays; WTC11 не подменяет SKNSH.
3. Начальная фиксированная схема B: на 128 Gosai примеров 32 auxiliary;
   auxiliary contexts выбирать равномерно, внутри context — случайно по train.
   Loss = Gosai raw MAE + 0.25 × auxiliary Huber(delta=1) на стандартизованной
   auxiliary activity. Средние/SD только auxiliary train, отдельно по context.
   Эти коэффициенты — гипотеза первого опыта, не результат оптимизации.
4. Реальный 200bp insert сохранять целиком; input masks/length handling проверить.
   Биологические ориентации lentiMPRA сохраняют свои измеренные метки.
   Не делать same-label RC augmentation этих вставок. BN и статистики смешанных
   assays — отдельный риск; логировать проверку сдвига feature statistics.
5. Проверить перед обучением: zero-weight auxiliary loss воспроизводит Gosai
   forward/gradients; padding не меняет predictions; auxiliary labels не попадают
   в primary targets; запрет held chromosomes/exact-RC/overlap-group crossings;
   экспорт без auxiliary heads совпадает с primary output до экспорта.
6. A и B стартуют из одинаковых весов, с одинаковым новым optimizer state,
   LR schedule, EMA, seed11, primary batches, primary update count и cadence.
   Использовать inherited/backbone LR 9e-5 и LR новых Expanded-блоков 3e-4,
   AdamW wd0.01, EMA0.999; новую auxiliary голову обучать с LR3e-4.
   Короткий первый rung — четыре прохода Gosai, однократный cosine до нуля.
   Оптимизатор/порядок выборки auxiliary не должны менять primary shuffle RNG.
7. GPU0 admission/profile максимум 120s; A/B по максимуму 2400s каждое.
   Общий hard cap наследует ФАКТИЧЕСКИЙ остаток HPO, а не новые четыре часа.
   На момент проверки остаток 5736.06698s. Прерванный rung не объявлять проигрышем
   гипотезы; не выбирать более быстрый результат на меньшем числе updates.
   Если профиль показывает, что обе ветви не укладываются, ДО старта зафиксировать
   одинаковый меньший update count. B дороже из-за auxiliary compute: сообщать
   wall time и primary/auxiliary exposure отдельно.
8. Сохранять full validation каждую четверть прохода; первичный показатель —
   средняя raw MAE по трём Gosai клеткам, затем per-cell MAE и общая calibration.
   Продолжать только если B лучше matched A минимум на 1%, лучше исходного
   checkpoint минимум на 0.5% и ни одна клетка не ухудшилась более чем на 1%
   относительно A. Отдельно group-bootstrap по loci; пограничный результат
   считать неопределённым, не доказанной победой.
9. При перспективном результате нужен paired A/B seed23 и достаточный отдельный
   заранее ограниченный бюджет; автоматически не выделять новые часы. Выбирать
   конфигурацию по validation. Только зафиксированный победитель — один test.
   Нынешний публичный test уже изучался в проекте: он не новый независимый holdout.

На inference вспомогательные головы удаляются, целевой размер остаётся
1 762 671 параметр. Их training-only стоимость следует измерить, не оценивать
как нулевую. Нет teacher predictions в роли экспериментальных labels.

Это сравнение с расширенными обучающими данными: даже при победе нельзя называть
его превосходством архитектуры на одинаковом train. В отчёте отдельно указывать
data advantage и deployment size. Сравнение на одинаковом Gosai train остаётся
самостоятельной строкой доказательств.

## Опыт F2: целевой readout, только после решения F1

Если F1 не помогает, сначала на validation выяснить распределение разрыва с
Malinois по клеткам/уровням activity, bias и дисперсии. Использовать одинаковую
групповую cross-fit affine calibration для обеих моделей как диагностику;
не выдавать calibration на всей validation за независимое подтверждение.

Текущий encoder сводит четыре позиционных bin к 144 признакам. Это возможное,
но не доказанное узкое место. Единственное следующее изменение: отдельный для
клеток небольшой позиционный readout от encoder feature map с residual-выходом,
инициализированным нулём. Сохранить старый путь и начальные predictions;
ограничить общий deploy-размер 2M. Проверить одинаковый контроль continuation.
Прежние positional/cell варианты не выиграли, поэтому сам attention не является
обоснованием ожидать успеха. Не менять одновременно backbone, loss и sampling.

## Дальнейшее развитие и критерий остановки

При отрицательных F1/F2 не запускать бесконечную серию случайных блоков.
Следующий самостоятельный ресурс — SuRE/другие реальные MPRA (включая измеренные
synthetic libraries), после проверки прав, координат/assembly, source и splits.
Синтетическая DNA без экспериментальной активности не даёт новых истинных меток.

Если выигрыш требует большего teacher, можно отдельно рассмотреть distillation,
но это дополнительный этап со своим контролем, не условие первого успеха.
До достижения качества маленькая модель остаётся efficiency trade-off,
а не универсально лучшей моделью. Полезность будущего релиза подтверждать также
ранжированием измеренных вариантов, переносом между assays и новым внешним
holdout; нынешняя edit-map ветка пока не прошла собственный quality gate.

## Реализация F1 (23Nov)

Versioned learner: `src/minimol/training/reg_joint_functional.py`;
entry point: `PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python scripts/run_reg_functional.py`.
Config: `configs/evaluation/reg_functional_v1.json`. Stage: `artifacts/reg_functional_v1`.
Пять CPU-тестов проверяют zero-loss gradient/RNG parity, auxiliary encoder gradients,
padding/export, held group/chromosome/RC guards и независимый balanced sampler.
В encoder GroupNorm; BatchNorm running statistics отсутствуют. Auxiliary RNG
изолирован от primary dropout RNG. Auxiliary label columns читаются с parquet
predicate split=train; source-held metadata используются отдельно без активности.
Profile фиксирует число updates по скорости, без выбора по метрикам.
У baseline checkpoint есть право остаться победителем, если продолжение ухудшает
validation. Полный validation всегда FP32, с тем же inference batch128.
StagePlan сохраняет hashes новых sources и наследуемых inputs; существующий
coordinator учитывает время и ограничивает каждый job. Не перезапускать stage
с нуля: при прерывании проверить journal/затраты, snapshots не поддерживают
автоматический mid-epoch replay. Paired seed23 не запускается автоматически.
