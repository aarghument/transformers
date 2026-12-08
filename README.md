# Sentiment Analysis с BERT

## Описание
Проект по анализу тональности текстов с использованием трансформеров.

## Структура
- `fine_tuned_model/` — обученная модель
- `api.py` — FastAPI приложение
- `reports/error_analysis.txt` — анализ ошибок
- `reports/comparison_results.txt` — сравнение моделей


## Запуск демо


### Запуск приложения FastAPI:
```bash
pip install fastapi uvicorn transformers torch
uvicorn api:app --reload
```
API будет доступен на http://127.0.0.1:8000

## Результаты

### Fine-tuned модель:
- F1 (macro): 0.9531
- Accuracy: 0.9540

### Baseline модель:
- F1 (macro): 0.6082
- Accuracy: 0.6280


### Улучшение:
- F1 difference: +0.3449
- Accuracy difference: +0.3260
- 
## Использование в коде
```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('./fine_tuned_model')
tokenizer = AutoTokenizer.from_pretrained('./fine_tuned_model')

# Предсказание
inputs = tokenizer("Your text here", return_tensors="pt")
outputs = model(**inputs)
pred = torch.argmax(outputs.logits, dim=1)
```

## Требования
- Python 3.12
- transformers
- torch
- fastapi, uvicorn (для демо)
