import ast

import pytest  # type: ignore[import-not-found]

from deriv import Deriver


def _derive(node: ast.AST, by: str = "x") -> ast.AST:
    return Deriver(by).visit(node)


def _const(value) -> ast.Constant:
    return ast.Constant(value=value)


def _name(id_: str) -> ast.Name:
    return ast.Name(id=id_)


def _binop(left, right, op) -> ast.BinOp:
    return ast.BinOp(left=left, right=right, op=op)


class TestDeriverConstant:
    def test_int_constant(self):
        result = _derive(_const(5))
        assert isinstance(result, ast.Constant) and result.value == 0

    def test_float_constant(self):
        result = _derive(_const(3.14))
        assert isinstance(result, ast.Constant) and result.value == 0


class TestDeriverName:
    def test_same_variable(self):
        result = _derive(_name("x"), "x")
        assert isinstance(result, ast.Constant) and result.value == 1

    def test_different_variable(self):
        result = _derive(_name("y"), "x")
        assert isinstance(result, ast.Constant) and result.value == 0


class TestDeriverUnaryOp:
    def test_usub(self):
        node = ast.UnaryOp(op=ast.USub(), operand=_name("x"))
        result = _derive(node, "x")
        assert isinstance(result, ast.UnaryOp)
        assert isinstance(result.op, ast.USub)
        assert isinstance(result.operand, ast.Constant) and result.operand.value == 1

    def test_usub_constant(self):
        node = ast.UnaryOp(op=ast.USub(), operand=_const(5))
        result = _derive(node, "x")
        assert isinstance(result, ast.UnaryOp)
        assert isinstance(result.operand, ast.Constant) and result.operand.value == 0


class TestDeriverBinOp:
    def test_add(self):
        node = _binop(_name("x"), _name("y"), ast.Add())
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Add)
        assert isinstance(result.left, ast.Constant) and result.left.value == 1
        assert isinstance(result.right, ast.Constant) and result.right.value == 0

    def test_sub(self):
        node = _binop(_name("x"), _name("y"), ast.Sub())
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Sub)
        assert isinstance(result.left, ast.Constant) and result.left.value == 1
        assert isinstance(result.right, ast.Constant) and result.right.value == 0

    def test_mult_product_rule(self):
        node = _binop(_name("x"), _name("y"), ast.Mult())
        result = _derive(node, "x")
        # d(x*y)/dx = 1*y + x*0
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Add)

    def test_div_quotient_rule(self):
        node = _binop(_name("x"), _name("y"), ast.Div())
        result = _derive(node, "x")
        # d(x/y)/dx = (1*y - x*0) / y^2
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Div)

    def test_pow(self):
        node = _binop(_name("x"), _const(2), ast.Pow())
        result = _derive(node, "x")
        # d(x^2)/dx = x^2 * (0*ln(x) + 2*1/x)
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)


class TestDeriverCall:
    def test_sin(self):
        node = ast.Call(func=_name("sin"), args=[_name("x")])
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)
        assert isinstance(result.left, ast.Call)
        assert isinstance(result.left.func, ast.Name) and result.left.func.id == "cos"

    def test_cos(self):
        node = ast.Call(func=_name("cos"), args=[_name("x")])
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)
        assert isinstance(result.left, ast.UnaryOp)

    def test_ln(self):
        node = ast.Call(func=_name("ln"), args=[_name("x")])
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)
        assert isinstance(result.left, ast.BinOp) and isinstance(
            result.left.op, ast.Div
        )

    def test_exp(self):
        node = ast.Call(func=_name("exp"), args=[_name("x")])
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)
        assert isinstance(result.left, ast.Call)
        assert isinstance(result.left.func, ast.Name) and result.left.func.id == "exp"

    def test_sqrt(self):
        node = ast.Call(func=_name("sqrt"), args=[_name("x")])
        result = _derive(node, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Mult)

    def test_unknown_func_raises(self):
        node = ast.Call(func=_name("tan"), args=[_name("x")])
        with pytest.raises(RuntimeError, match="Unknown func name"):
            _derive(node, "x")


class TestDeriverModuleExpr:
    def test_visit_module(self):
        inner = _binop(_name("x"), _const(1), ast.Add())
        module = ast.Module(body=[ast.Expr(value=inner)], type_ignores=[])
        result = _derive(module, "x")
        assert isinstance(result, ast.BinOp) and isinstance(result.op, ast.Add)

    def test_visit_expr(self):
        inner = _name("x")
        expr = ast.Expr(value=inner)
        result = _derive(expr, "x")
        assert isinstance(result, ast.Constant) and result.value == 1
