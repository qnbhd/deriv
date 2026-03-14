import ast
import io

from deriv import Printer


def _print_node(node: ast.AST) -> str:
    stream = io.StringIO()
    Printer(stream).visit(node)
    return stream.getvalue()


class TestPrinterConstant:
    def test_int(self):
        assert _print_node(ast.Constant(value=42)) == "42"

    def test_zero(self):
        assert _print_node(ast.Constant(value=0)) == "0"

    def test_float(self):
        assert _print_node(ast.Constant(value=3.14)) == "3.14"

    def test_negative_int(self):
        assert _print_node(ast.Constant(value=-5)) == "-5"


class TestPrinterName:
    def test_single_char(self):
        assert _print_node(ast.Name(id="x")) == "x"

    def test_multi_char(self):
        assert _print_node(ast.Name(id="alpha")) == "alpha"


class TestPrinterUnaryOp:
    def test_usub_name(self):
        node = ast.UnaryOp(op=ast.USub(), operand=ast.Name(id="x"))
        assert _print_node(node) == "-x"

    def test_uadd_name(self):
        node = ast.UnaryOp(op=ast.UAdd(), operand=ast.Name(id="x"))
        assert _print_node(node) == "+x"

    def test_usub_constant(self):
        node = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=3))
        assert _print_node(node) == "-3"


class TestPrinterBinOp:
    def test_add(self):
        node = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Add())
        assert _print_node(node) == "x + y"

    def test_sub(self):
        node = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Sub())
        assert _print_node(node) == "x - y"

    def test_mult(self):
        node = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Mult())
        assert _print_node(node) == "x * y"

    def test_div(self):
        node = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Div())
        assert _print_node(node) == "x / y"

    def test_pow(self):
        node = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Pow())
        assert _print_node(node) == "x ^ y"

    def test_parens_mult_with_binop_left(self):
        """Multiplication with a BinOp on the left should add parens."""
        inner = ast.BinOp(left=ast.Name(id="a"), right=ast.Name(id="b"), op=ast.Add())
        node = ast.BinOp(left=inner, right=ast.Name(id="c"), op=ast.Mult())
        assert _print_node(node) == "(a + b) * c"

    def test_parens_mult_with_binop_right(self):
        """Multiplication with a BinOp on the right should add parens."""
        inner = ast.BinOp(left=ast.Name(id="a"), right=ast.Name(id="b"), op=ast.Add())
        node = ast.BinOp(left=ast.Name(id="c"), right=inner, op=ast.Mult())
        assert _print_node(node) == "c * (a + b)"

    def test_parens_div_with_binop_left(self):
        """Division with a BinOp on the left should add parens."""
        inner = ast.BinOp(left=ast.Name(id="a"), right=ast.Name(id="b"), op=ast.Sub())
        node = ast.BinOp(left=inner, right=ast.Name(id="c"), op=ast.Div())
        assert _print_node(node) == "(a - b) / c"

    def test_no_parens_mult_with_constant(self):
        """Multiplication with constants should not add parens."""
        node = ast.BinOp(
            left=ast.Constant(value=2), right=ast.Name(id="x"), op=ast.Mult()
        )
        assert _print_node(node) == "2 * x"

    def test_no_parens_mult_with_call(self):
        """Multiplication with a Call node should not add parens."""
        call = ast.Call(func=ast.Name(id="sin"), args=[ast.Name(id="x")])
        node = ast.BinOp(left=call, right=ast.Name(id="y"), op=ast.Mult())
        assert _print_node(node) == "sin(x) * y"

    def test_no_parens_mult_with_unaryop(self):
        """Multiplication with a UnaryOp should not add parens."""
        unary = ast.UnaryOp(op=ast.USub(), operand=ast.Name(id="x"))
        node = ast.BinOp(left=unary, right=ast.Name(id="y"), op=ast.Mult())
        assert _print_node(node) == "-x * y"

    def test_no_parens_add_with_binop(self):
        """Addition does not require parens around sub-expressions."""
        inner = ast.BinOp(left=ast.Name(id="a"), right=ast.Name(id="b"), op=ast.Mult())
        node = ast.BinOp(left=inner, right=ast.Name(id="c"), op=ast.Add())
        assert _print_node(node) == "a * b + c"


class TestPrinterCall:
    def test_single_arg(self):
        node = ast.Call(func=ast.Name(id="sin"), args=[ast.Name(id="x")])
        assert _print_node(node) == "sin(x)"

    def test_nested_call(self):
        inner = ast.Call(func=ast.Name(id="sin"), args=[ast.Name(id="x")])
        outer = ast.Call(func=ast.Name(id="cos"), args=[inner])
        assert _print_node(outer) == "cos(sin(x))"

    def test_call_with_expr_arg(self):
        arg = ast.BinOp(left=ast.Name(id="x"), right=ast.Name(id="y"), op=ast.Add())
        node = ast.Call(func=ast.Name(id="ln"), args=[arg])
        assert _print_node(node) == "ln(x + y)"
