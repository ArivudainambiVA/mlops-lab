"""A tiny model used by the serving, promotion and signature tests. It lives in its own module
so that pickle can find the class again when the model is loaded."""


class Doubler:
    def predict(self, rows: list[list[float]]) -> list[float]:
        return [sum(row) * 2 for row in rows]


class Estimator:
    """Has get_params(), like a scikit-learn estimator, so autolog has something to record."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {"alpha": 0.5, "fit_intercept": True, "extra": None}
