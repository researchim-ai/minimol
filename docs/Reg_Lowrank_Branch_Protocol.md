# После насыщения projection: одна проверка capacity внутри encoder

Fold-only контроль прошёл full58811parity (max2,861e-6/mean1,626e-7, MAEdrift−2,95e-9),
сохраняет2 043 172params и исходную функцию исследовательского rank64 parent.
Он быстрее в resident GPU inference batch1/128 примерно1,110×/1,084×.
Рост projection64→68 далMAE0,37746109 против0,37747841, но CI к parent включает0;
NO_GO_RESEARCH, оба gates не пройдены. Не продолжать этот размер projection вслепую.

User continuation ещё активен. После этого отрицательного результата фиксируем
**один** другой узел по уже измеренным train-only isolated output curves:
expanded.encoder.blocks.4.mix имеет rank8, output-distortion около0,000379MSE.
Проекция rank64 остаётся прежней. Расширяем средний nonlinear gated mix8→20,
добавляя10 368DOF. С учётом folding итог **2 053 540<=2 053 591**: half-Malinois cap
не меняется. Гипотеза — восстановить комбинации intermediate features, а не только
читать те же финальные признаки большей projection. Причинная биология не доказана.

Новые right directions из собственного dense teacher вне row span source;
new left columns0. Старые used weights и biases заморожены, gradient masks/WD0.
Никаких новых external heads/архивов/data/test/Malinois supervision. Source —
`reg_lowrank_folded_reference_v1.json`, источник по качеству всё ещё exploratory;
primary437872df… /0,378018638 не заменяется и gates не смягчаются.

Train-only:32768wide DNA/2048probe прежнего SHA-order с исключением probe/calibration.
Cache входа mix и residual skip (288+144channels×200FP32), mask и construct mean:
около12GB GPU RAM, **не пишется на диск** и не содержит копию measured labels.
Внутри cache-only fit recompute nonlinear mix, frozen output и оставшийся encoder,
positional pooling/mean heads; градиенты доходят до новых directions. Полный
remaining encoder не игнорируется. Native/right-padding/mask и cached/end-to-end
parity проверяются до fit и после reload. Инициализация сохраняет функцию.

Fixed own-ensemble MSE,16полных calibration проходов/seed11/AdamW3e-4/WD0/cosine/clip1.
Batch128/256/512 выбирается только по actual training speed/memory; все шаги и
finalization с1.3margin+90s должны поместиться в один cap360sGPU0. Memory guard
и profile<=20GiB, OOM/нехватка времени=>NOT_ADMITTED, без срезания horizon.
Best только по TRAIN-probe MSE, включая init. Общий frozen cached optimization
schedule переиспользуется в отдельном module namespace; package globals неизменны.

После выбора один reload и full58811validation. Cumulative primary gate>=0,25%
MAE к тому же fixed0,378018638, negative CI/guards к primary и rank64parent;
incremental>=0,25% отдельно. Legacy compact/Malinois и предыдущий rank68 сообщаются.
Это адаптивный дополнительный опыт после projection NO_GO, не независимый release
и не заранее объявленный с самого начала всей кампании grid. Все endpoints/epoch
и отрицательные результаты сохраняются. Source/primary не переписываются.

Новый allocation0, inherited remaining58346,204147293s после106,714273878s fold
этапа. Ни GPU1, ни новых суток/reset, ни автоматических repeats/follow-on.
При отсутствии качества остановиться с проверенной folded execution версией,
а не изобретать очередной rank sweep в этом запросе. Веса/arrays ignored/LOCAL_USE.
