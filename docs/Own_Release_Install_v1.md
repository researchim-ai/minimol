# Own-model release: единая установка

Локальный набор 9 декабря 2026: неизменённый `own_series_v2` (23 профиля)
и evaluated MegaScale (42k/602, два профиля). Это **25 конфигураций inference**,
не 25 независимых архитектур. В серии есть RNA translation/stability, CYP,
solubility, GB1 и отдельный экспериментальный BBB-профиль: его выигрыш
не подтверждён, включение в техническую проверку не делает его основной моделью.
Новый набор не заменяет старую unified release v2 и не публикуется автоматически.

Набор: `artifacts/own_install_release_v1/release`. Он содержит wheel, два архива
моделей, установщик, архивный verifier, требования зависимостей и этот документ.
Полные датасеты/экспериментальные targets не добавлены. В исходных пакетах
сохранены notices и собственные условия данных; допустимые собственные веса
Apache-2.0. Синтетический MegaScale пример не является биологическим benchmark.

Из каталога, содержащего набор, сначала можно выполнить только проверку:

```bash
python /absolute/path/to/release/install_own_release_v1.py /absolute/path/to/release
```

Установить в **новый** каталог с отдельным venv и запустить все примеры:

```bash
python /absolute/path/to/release/install_own_release_v1.py /absolute/path/to/release \
  --out /absolute/path/to/new-minimol-install
```

По умолчанию venv изолирован от системных пакетов; pip скачивает зависимости
из настроенного Python index и CPU PyTorch index. Требования фиксируют CPU Torch
и ограничения прямых зависимостей, но **не являются полным transitive/hash lock**.
Это режим установки, а не утверждение, что он уже проверен на чистой машине.
Ограничение поддержки: Python 3.12/Linux x86_64 — фактическое окружение локальной
проверки; наличие wheel зависимостей для иных платформ отдельно не установлено.

Для офлайн-проверки с уже имеющимися зависимостями есть явный режим:

```bash
python /absolute/path/to/release/install_own_release_v1.py /absolute/path/to/release \
  --out /absolute/path/to/new-minimol-install --system-site-packages
```

Он не скачивает зависимости и **не считается чистой установкой**. Wheel ставится
с `--no-deps`. Установщик сверяет SHA/размеры всех assets и безопасный полный
список членов архивов до создания output; не перезаписывает существующий output.
Checksum подтверждает согласованность набора; подлинность издателя требует
получения SHA release.json из доверенного источника.

После установки доступны:

```bash
/absolute/path/to/new-minimol-install/env/bin/minimol-lab series list \
  --root /absolute/path/to/new-minimol-install/series/minimol-own-extended-v2
/absolute/path/to/new-minimol-install/env/bin/minimol-lab megascale inspect \
  --package /absolute/path/to/new-minimol-install/megascale/minimol-megascale-residual-42k-evaluated-v1
```

`report.json` содержит результаты 23 golden-example replay и двух MegaScale
smoke-профилей, режим зависимостей, SHA набора и пути моделей.
`environment.stdout.log` фиксирует версии; stdout/stderr каждого шага отдельны.
При ошибке остаются `failure.json` и частичное окружение для диагностики;
для новой попытки нужен новый output. Восстановление прерванной установки
не реализовано. Smoke/replay не являются новым подтверждением качества.

Научный результат и ограничения: [MegaScale TEST](MegaScale_Holdout_v1.md),
[серия v2](Own_Series_Extended_v2.md). Оба stability TEST использованы:
их технический replay допустим, подбор модели по ним не выполняется.
