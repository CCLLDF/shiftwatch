# ShiftWatch

Модель оценивает риск отказа станка в ближайшую смену по восьми замерам вибрации, температуры и нагрузки. Перед сменой бригада получает список станков с самым высоким риском.

При лимите в 5 проверок на 100 станков логистическая регрессия нашла 77 из 194 отказов на синтетических данных за 113 тестовых смен. Отбор по вибрации нашёл 58.

[Сравнение методов](evaluation.ipynb) · [Метрики](artifacts/metrics.json)

## Требования

- Python 3.12 и pip
- NumPy 2.3.5 из `requirements.txt`
- Для запуска ячеек `evaluation.ipynb` нужен Jupyter или VS Code с расширением Jupyter и Python-ядром.

Данные генерируются локально. Веса модели включены в репозиторий. Для просмотра таблицы достаточно открыть `demo.html` в браузере.

## Установка

Выполняй команды из корня проекта.

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux и macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Запуск API

```sh
python -m shiftwatch.api
```

Во втором терминале из корня проекта выполни команды ниже. В Windows PowerShell используй `curl.exe` вместо `curl`.

```sh
curl http://127.0.0.1:8000/health
curl -H "Content-Type: application/json" --data-binary "@examples/request.json" http://127.0.0.1:8000/rank
```

Первый запрос возвращает статус `ready`. Второй выбирает станок `M-017` из [примера](examples/request.json). Остановить сервер можно через `Ctrl+C`.

## Тесты, обучение и обновление таблицы

```sh
python -m unittest discover -s tests -v
python -m shiftwatch.train
python -m shiftwatch.demo
```

