from kfp import dsl, compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics


@dsl.component(
    base_image="python:3.10",
)
def prepare_data(dataset: Output[Dataset]):
    import csv

    rows = [
        (1, 2.1), (2, 4.0), (3, 6.2), (4, 8.1),
        (5, 10.2), (6, 12.0), (7, 14.1), (8, 16.2),
        (9, 18.0), (10, 20.1)
    ]

    with open(dataset.path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        writer.writerows(rows)

    print(f"Подготовлено записей: {len(rows)}")


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["scikit-learn==1.5.2", "joblib==1.4.2"],
)
def train_model(dataset: Input[Dataset], model: Output[Model]):
    import csv
    import joblib
    from sklearn.linear_model import LinearRegression

    with open(dataset.path) as f:
        rows = list(csv.DictReader(f))

    x = [[float(row["x"])] for row in rows]
    y = [float(row["y"]) for row in rows]

    regressor = LinearRegression()
    regressor.fit(x, y)

    joblib.dump(regressor, model.path)

    print("Модель линейной регрессии обучена")
    print(f"Коэффициент: {regressor.coef_[0]:.4f}")
    print(f"Свободный член: {regressor.intercept_:.4f}")


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["scikit-learn==1.5.2", "joblib==1.4.2"],
)
def evaluate_model(
    dataset: Input[Dataset],
    model: Input[Model],
    metrics: Output[Metrics],
):
    import csv
    import joblib
    from sklearn.metrics import mean_squared_error, r2_score

    with open(dataset.path) as f:
        rows = list(csv.DictReader(f))

    x = [[float(row["x"])] for row in rows]
    y = [float(row["y"]) for row in rows]

    regressor = joblib.load(model.path)
    predictions = regressor.predict(x)

    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)

    metrics.log_metric("MSE", float(mse))
    metrics.log_metric("R2", float(r2))

    print(f"MSE: {mse:.6f}")
    print(f"R2: {r2:.6f}")
    print(f"Прогноз для x=11: {regressor.predict([[11]])[0]:.4f}")


@dsl.pipeline(
    name="linear-regression-mlops",
    description="Pipeline подготовки данных, обучения и оценки модели",
)
def mlops_pipeline():
    data = prepare_data()

    training = train_model(
        dataset=data.outputs["dataset"]
    )

    evaluate_model(
        dataset=data.outputs["dataset"],
        model=training.outputs["model"],
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mlops_pipeline,
        package_path="pipeline.yaml",
    )
    print("Pipeline успешно скомпилирован: pipeline.yaml")
