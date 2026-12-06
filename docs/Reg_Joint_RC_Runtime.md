# Joint-RC: оптимизация исполнения, без новых весов

`src/minimol/reg_joint_rc_runtime.py` даёт opt-in wrapper `JointRCEnsemble` и
`load_joint_rc(path,sha,device)`. Checkpoint остаётся прежним: все параметры,
две ветви, фиксированное50/50 и три views сохраняются. Вместо двух вызовов
construct encoder выполняется один с concatenated forward+RC batch; результаты
разделяются и усредняются. Expanded path не меняется. Wrapper не сериализуется
как новая обученная модель и не заменяет текущий runtime по умолчанию.

Нужен eval для всех construct normalization/dropout modules: BatchNorm в train
смешивал бы две ориентации, меняя функцию. Mixed/train modes отклоняются.
Eval не отключает autograd; CPU tests проверяют outputs и gradients на реальной
ConstructRegV2 с200/103nt masks, parameter identity и отказ при mixed BN mode.
Два теста PASS/Ruff PASS. Текущее measured обучение этим wrapper не изменялось.

CPU-проверка на исходном2053557params checkpoint437872df… выполнена без GPU и
без activity labels: первые128train DNA, FP32,2threads,3warmup/10repetitions.
Batch1 median10,830→8,655ms,1,251×speedup; maxpredictiondelta3,73e-8.
Batch128 median2,049→2,185s,0,938×speedup (медленнее), delta0. Поэтому
ускорение зависит от batch/device; общего speedup не заявляем. Receipt:
`artifacts/reg_joint_rc_cpu_v1/report.json`. Это исследовательский resident-model
замер, не web-serving SLA и не новая biological quality.

Подготовлен `scripts/benchmark_reg_joint_rc.py`: запуск только после verified
окончания обоих GPU0 measured/growth stages; shared old allocation, отдельный cap120s.
Одинаковые веса/FP32/TF32 settings, interleaved timings batch1/128/512,
3warmup/12repetitions, память и полный58811validation numerical parity относительно
saved source predictions. Encoding/loading/transfer исключены из timing и явно
указаны. Gate:maxdrift<.001, meandrift<.0001 и |MAEdelta|<1e-5. Никаких test
inputs/labels, новых weights или default switch. Плохой parity/speed результат
сохраняется, а не объявляется универсальным улучшением. GPU-результаты записываются
в отдельный report, не меняют этот protocol.
