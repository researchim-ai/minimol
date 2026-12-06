# Сначала один полный measured-label кандидат, не два неполных

Первый stage `reg_lowrank_measured_v1` завершился **NOT_ADMITTED**:
реальный профиль BF16 наGPU0 дал256→1179examples/s/9,14GB и
512→1659examples/s/17,19GB. Две arms по2полные627661train-эпохи требуют
conservative2238,82s при доступных1169,71s. Ни одной обучающей эпохи не начато;
профильные веса выброшены. Фактические11,975596507s списаны и сохраняются.

Чтобы проверить содержательное изменение с сохранением полного горизонта,
следующий этап имеет **одну** arm MAE+0.25MSE,2полные эпохи. MAE-only контроль
не запускается. Не утверждать isolated causal benefit MSE относительно MAE:
это supervised continuation recipe против frozen исходной модели.
Архитектура/инициализация/LR/optimizer/BN/EMA/data/split/precision/epochs/selection
прежние; изменились только число arms и конечный cap. Никакого подбора lambda,
укороченного horizon, нового source или старта с профильных весов.

Тот же actual BF16 профиль с тем же balanced objective переиспользуется с SHA,
без повторения. Full-horizon projection для1arm:1254,41s с прежними1.3margin+270s.
Общий конечный cap опыта увеличен агентом20→25min внутри уже имеющегося allocation;
пользователь уведомлён до запуска. Это не новый24h allocation и не сброс
потраченного: новыйcap1488,024403493s +11,975596507s =1500s.

Версия2 импортирует неизменённый v1 runner, меняет только его in-memory ROOT,
admission и корректную маркировку single-arm результата. Исходные configs,
protocol/tests/source, failed admission и receipts остаются неизменны.
Обязательные проверки: verified completed NOT_ADMITTED parent, идентичность всех
config fields кромеarms/cap, exactlybalanced arm, same2epoch horizon, cumulative
budget, frozen source hash. Модель и selectors загружаются из исходного checkpoint.
Все data/quality guards, exact replay/resume и export checks описаны в
`Reg_Lowrank_Measured_Protocol.md`; отсутствие matched control зафиксировано явно.

Root`artifacts/reg_lowrank_measured_v2`, GPU0only, remaining original allowance
59488,194014435s. Дальнейших arms/test/release автоматически нет.
