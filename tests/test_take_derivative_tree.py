import ast

from deriv import take_derivative_tree


class TestTakeDerivativeTreeStringInput:
    def test_returns_ast_node(self):
        result = take_derivative_tree("x", "x")
        assert isinstance(result, ast.AST)

    def test_caret_replacement(self):
        result = take_derivative_tree("x^2", "x")
        assert isinstance(result, ast.AST)

    def test_double_star_also_works(self):
        result = take_derivative_tree("x**2", "x")
        assert isinstance(result, ast.AST)


class TestTakeDerivativeTreeASTInput:
    def test_accepts_ast(self):
        tree = ast.parse("x + y")
        result = take_derivative_tree(tree, "x")
        assert isinstance(result, ast.AST)

    def test_ast_constant(self):
        tree = ast.parse("42")
        result = take_derivative_tree(tree, "x")
        assert isinstance(result, ast.Constant) and result.value == 0

    def test_ast_variable(self):
        tree = ast.parse("x")
        result = take_derivative_tree(tree, "x")
        assert isinstance(result, ast.Constant) and result.value == 1
