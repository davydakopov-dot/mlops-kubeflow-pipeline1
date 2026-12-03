# ML Ops Pipeline

Навчальний проєкт зі створення ML Ops Pipeline
за допомогою Kubeflow Pipelines у локальному Kubernetes.

## Етапи pipeline

1. prepare_data — підготовка тестових даних.
2. train_model — навчання моделі лінійної регресії.
3. evaluate_model — оцінювання точності моделі та прогнозування.

## Технології

- Python 3.10
- Kubeflow Pipelines 2.18.2
- Kubernetes
- Minikube
- Docker
- scikit-learn

## Результати виконання

Статус pipeline: Succeeded.

- Кількість записів: 10
- Коефіцієнт моделі: 1.9988
- Вільний член: 0.1067
- MSE: 0.005988
- R²: 0.999818
- Прогноз для x = 11: 22.0933
