# Новая архитектурная гипотеза: сохранить локальные пики encoder

Пользователь просит получить более сильную компактную модель после отрицательного
context-head сравнения. Никакого продолжения той серии scalar/output corrections.

## Проверяемый информационный bottleneck

ConstructRegV2 выдаёт256×75последовательностных activations после трёх maxpool2.
AdaptiveAvgPool75→8 сохраняет среднее каждого региона, теряя внутрибиновые peaks.
Два разных activation pattern с одинаковыми средними становятся неразличимы для
последующего384projection/privateheads. Это математическое ограничение operator,
**не доказанная причина** отставания на биологических данных. RF278 уже покрывает
insert200, поэтому здесь не заявляется нехватка receptive field.

Новая PeakResidualPool:

```text
pooled = average(x) + tanh(g[channel]) * (maximum(x) - average(x))
```

g256начинается с нуля. Исходные learned weights и outputs сохраняются точно на
CPU, включая короткие вставки, masks и полный600bpRC. Signed residual coefficient
не является probability/convex mixture. Следующие слои получают новую статистику,
а не ещё один прогноз другой сети. Модель имеет **1,884,483параметра**, всего256
сверх1,884,227базы; она меньше половины4,107,183Malinois.

## Один законченный короткий рецепт

Источник —1.884MweakKD checkpointc7abdf6c… (сам источник имеет KD ancestry).
Текущая stage использует только реальные train activity labels и MAE. Полный
train627661, validation58811, тот же QC/assays/vector. Всего **6фиксированных
эпох** с обучением ВСЕГО encoder/project/privateheads и новых peakweights.
BaseLR3e-5, peakLR3e-4, peakweightdecay0/base.01, AdamW/cosine6epochs/clip1,
BF16, EMA.999**(actualbatch/128), stochastic fullconstructRC, FP32val128.

Batch512 и1024 проверяются только по throughput, памяти<=20GiB и ненулевому
peakgradient наtrain.15настоящихsteps/case (3warmup+12timed), profile weights
выбрасываются. Batch выбирается по скорости, не по метрикам. Перед actualfit RNG/
model/optimizer сбрасываются в исходный config. Число предъявлений6×627661,
optimizer steps и trueBNbatch явно сохраняются; нет false update-matched claim.

Это один architecture-plus-training recipe против существующих frozen references.
Нет дополнительного шестиепохового unchanged-pool control; нельзя приписать весь
возможный эффект строго одному pool. Цель — проверить качество кандидата при
заданном бюджете, не строить новую таблицу sweeps. Исторические3epoch fine-tunes
не объявляются matched6epoch controls. Отрицательный короткий результат также
не исключает обучение такой архитектуры с нуля.

## Guarded selection и проверка

RawminimumMAE и guard-constrained minimumMAE сохраняются отдельно, initialweights
включены. Referenceguards прежнегоweakKD: каждое cell/weak/moderate/strong MAE и
RMSE не хуже×1.005. Selectionepoch0 — не новый gain. Validation teacher/pseudo
labels не используются. Test inputs/labels не читаются.

Сохраняются peak gain norms/range, history, actual epochs/updates/presentations,
полный mid-epoch optimizer/EMA/loader/RNG replay. Reloaded raw/guarded checkpoints
проходят full-validation parity с |MAEdelta|<=1e-5. Инициализация дополнительно
проверяется на1024реальныхTRAINinputs до optimization. PROMISING: полные6эпох,
guardedepoch>0, всеguards, >=.25%gain против priorbestMAE0.38426096 и negative
descriptive locusCI. Malinois target0.38182421 остаётся отдельным ориентиром.
Validation повторно использована, это не независимое подтверждение/SOTA.

## Compute и lineage

Новый явно запрошенный этап: GPU0, cap1200s, внутри originalremaining61057.241112473s
после завершённогоcontext-headcost199.692793258s. Newallocation0, никаких новых24h
и сброса старых caps. Admission требует6N/rate×1.25+140s в оставшемся времени.
Если оба профиля не допускают6эпох, NOT_ADMITTED без сокращения horizon. Cap
включаетprofile/fit/export. Stop по cap — INCOMPLETE, не научный проигрыш.
Никакого автоматического test/следующего run/publication; GPU1 не используется.

Новые model/trainer/script/config/tests/protocol и ancestor inputs заморожены до
GPU запуска. Старые файлы/результаты не меняются. Sources/weights/data остаются
LOCAL_USE. Pipeline не использует external archive data из предыдущего аудита.

Root `artifacts/reg_construct_peak_pool_v1`, команда
`PYTHONPATH=src .venv/bin/python scripts/run_construct_peak_pool.py`.
`--resume` только явно, с неизменным config и уже списанным elapsedbudget;
batch/horizon из первогоadmission сохраняются, новыйprofile их не меняет.
