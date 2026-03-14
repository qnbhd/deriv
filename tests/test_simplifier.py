import ast

from deriv import Simplifier


def _simplify(node: ast.AST) -> ast.AST:
    return Simplifier().visit(node)


def _const(value) -> ast.Constant:
    return ast.Constant(value=value)


def _name(id_: str) -> ast.Name:
    return ast.Name(id=id_)


def _binop(left, right, op) -> ast.BinOp:
    return ast.BinOp(left=left, right=right, op=op)


class TestSimplifierConstantFolding:
    def test_add_constants(self):
        node = _binop(_const(2), _const(3), ast.Add())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 5

    def test_sub_constants(self):
        node = _binop(_const(7), _const(3), ast.Sub())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 4

    def test_mult_constants(self):
        node = _binop(_const(4), _const(5), ast.Mult())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 20

    def test_div_constants(self):
        node = _binop(_const(10), _const(2), ast.Div())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 5.0


class TestSimplifierZeroIdentity:
    def test_zero_plus_x(self):
        node = _binop(_const(0), _name("x"), ast.Add())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_x_plus_zero(self):
        node = _binop(_name("x"), _const(0), ast.Add())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_zero_minus_x(self):
        node = _binop(_const(0), _name("x"), ast.Sub())
        result = _simplify(node)
        assert isinstance(result, ast.UnaryOp)

    def test_x_minus_zero(self):
        node = _binop(_name("x"), _const(0), ast.Sub())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_zero_times_x(self):
        node = _binop(_const(0), _name("x"), ast.Mult())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 0

    def test_x_times_zero(self):
        node = _binop(_name("x"), _const(0), ast.Mult())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 0

    def test_zero_div_x(self):
        node = _binop(_const(0), _name("x"), ast.Div())
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 0


class TestSimplifierOneIdentity:
    def test_one_times_x(self):
        node = _binop(_const(1), _name("x"), ast.Mult())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_x_times_one(self):
        node = _binop(_name("x"), _const(1), ast.Mult())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_x_div_one(self):
        node = _binop(_name("x"), _const(1), ast.Div())
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"


class TestSimplifierUnaryOp:
    def test_uadd_removed(self):
        node = ast.UnaryOp(op=ast.UAdd(), operand=_name("x"))
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_usub_preserved(self):
        node = ast.UnaryOp(op=ast.USub(), operand=_name("x"))
        result = _simplify(node)
        assert isinstance(result, ast.UnaryOp)


class TestSimplifierPassthrough:
    def test_constant(self):
        node = _const(42)
        result = _simplify(node)
        assert isinstance(result, ast.Constant) and result.value == 42

    def test_name(self):
        node = _name("x")
        result = _simplify(node)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_call_simplifies_arg(self):
        arg = _binop(_const(0), _name("x"), ast.Add())
        node = ast.Call(func=ast.Name(id="sin"), args=[arg])
        result = _simplify(node)
        assert isinstance(result, ast.Call)
        assert isinstance(result.func, ast.Name) and result.func.id == "sin"
        assert isinstance(result.args[0], ast.Name) and result.args[0].id == "x"


class TestSimplifierModuleExpr:
    def test_visit_module(self):
        inner = _binop(_const(0), _name("x"), ast.Add())
        module = ast.Module(body=[ast.Expr(value=inner)], type_ignores=[])
        result = _simplify(module)
        assert isinstance(result, ast.Name) and result.id == "x"

    def test_visit_expr(self):
        inner = _binop(_name("x"), _const(0), ast.Sub())
        expr = ast.Expr(value=inner)
        result = _simplify(expr)
        assert isinstance(result, ast.Name) and result.id == "x"
