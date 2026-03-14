import pytest  # type: ignore[import-not-found]

from deriv import take_derivative


class TestPureConstants:
    def test_constant_sum(self):
        assert take_derivative("2 + 3", "x") == "0"

    def test_constant_product(self):
        assert take_derivative("2 * 3", "x") == "0"

    def test_constant_difference(self):
        assert take_derivative("5 - 2", "x") == "0"


class TestUnaryExpressions:
    def test_neg_variable(self):
        assert take_derivative("-x", "x") == "-1"

    def test_neg_constant(self):
        assert take_derivative("-5", "x") == "-0"


class TestDerivativeWrtAbsentVariable:
    def test_no_x_in_expr(self):
        assert take_derivative("y + z", "x") == "0"

    def test_no_x_product(self):
        assert take_derivative("y * z", "x") == "0"

    def test_function_of_other_var(self):
        assert take_derivative("sin(y)", "x") == "0"


class TestDeeperNesting:
    def test_sin_cos_ln(self):
        result = take_derivative("sin(cos(ln(x)))", "x")
        assert result  # non-empty string
        assert "sin" in result or "cos" in result

    def test_exp_of_sum(self):
        result = take_derivative("exp(x + y)", "x")
        assert "exp" in result

    def test_sqrt_of_product(self):
        result = take_derivative("sqrt(x * y)", "x")
        assert "sqrt" in result


class TestProductsOfFunctions:
    def test_sin_times_cos(self):
        result = take_derivative("sin(x) * cos(x)", "x")
        assert result
        assert "cos" in result and "sin" in result

    def test_exp_times_x(self):
        result = take_derivative("exp(x) * x", "x")
        assert "exp" in result

    def test_x_times_ln(self):
        result = take_derivative("x * ln(x)", "x")
        assert "ln" in result


class TestQuotientsOfFunctions:
    def test_sin_over_cos(self):
        result = take_derivative("sin(x) / cos(x)", "x")
        assert result
        assert "sin" in result or "cos" in result

    def test_x_over_exp(self):
        result = take_derivative("x / exp(x)", "x")
        assert "exp" in result


class TestHigherOrderDerivatives:
    def test_third_derivative_sin(self):
        expr = "sin(x)"
        expr = take_derivative(expr, "x")  # cos(x)
        expr = take_derivative(expr, "x")  # -sin(x)
        expr = take_derivative(expr, "x")
        assert expr == "-cos(x) * 1"

    def test_fourth_derivative_sin(self):
        expr = "sin(x)"
        for _ in range(4):
            expr = take_derivative(expr, "x")
        assert expr == "--sin(x) * 1"

    def test_second_derivative_exp(self):
        expr = "exp(x)"
        expr = take_derivative(expr, "x")
        assert expr == "exp(x)"
        expr = take_derivative(expr, "x")
        assert expr == "exp(x)"

    def test_repeated_derivative_polynomial_like(self):
        # d/dx(x * x) = x + x (unsimplified product rule)
        expr = take_derivative("x * x", "x")
        assert expr  # non-empty


class TestCaretNotation:
    def test_caret_in_input(self):
        assert take_derivative("x^2", "x") == take_derivative("x**2", "x")


class TestUnknownFunction:
    def test_raises_runtime_error(self):
        with pytest.raises(RuntimeError, match="Unknown func name"):
            take_derivative("tan(x)", "x")
