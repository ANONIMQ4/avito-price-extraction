## 1. Установите зависимости

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Для запуска на NVIDIA GPU установите сборку PyTorch, совместимую с вашим драйвером CUDA.

## 2. Скачайте веса

```bash
gh release download v1.0.0 --repo ANONIMQ4/avito-price-extraction --pattern best_model.pt --dir model
```

## 3. Получите answer.csv

Входной CSV должен содержать колонки `chat_id,vertical,payload` в кодировке UTF-8. Используйте исходный `test.csv`.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe predict.py --input "C:\data\test.csv" --output "C:\data\answer.csv" --device auto
```

Linux / macOS:

```bash
.venv/bin/python predict.py --input /path/to/test.csv --output /path/to/answer.csv --device auto
```

`--device auto` использует CUDA при её доступности, иначе CPU. Для принудительного запуска на CPU добавьте `--device cpu --batch-size 1`. При нехватке GPU-памяти уменьшите `--batch-size` (по умолчанию 16).

Результат — CSV в UTF-8 с колонками `chat_id,target_price`. Если выходной файл уже существует, укажите другое имя.
