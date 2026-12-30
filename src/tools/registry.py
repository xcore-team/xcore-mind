"""
Registre des outils disponibles pour les agents.

Ajoute tes propres outils avec le décorateur @tool de LangChain,
puis enregistre-les via ToolRegistry.register().
"""
import ast
import datetime
import json
import math
import operator
from typing import Callable, Dict, List, Optional

from langchain_core.tools import tool, BaseTool


# ─────────────────────────────────────────────
#  Outils natifs
# ─────────────────────────────────────────────

@tool
def get_current_datetime() -> str:
    """Retourne la date et l'heure actuelles."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate(node: ast.AST):
    """Calcule un nœud arithmétique : l'expression vient d'un modèle, jamais d'eval()."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exposant trop grand")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Name) and isinstance(getattr(math, node.id, None), float):
        return getattr(math, node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        function = getattr(math, node.func.id, None)
        if callable(function) and not node.func.id.startswith("_"):
            return function(*(_evaluate(arg) for arg in node.args))
    raise ValueError("expression non prise en charge")


@tool
def calculate(expression: str) -> str:
    """
    Évalue une expression mathématique simple.
    Exemples: '2 + 2', 'sqrt(16)', '3 ** 4'
    """
    try:
        return str(_evaluate(ast.parse(expression.strip(), mode="eval").body))
    except Exception as exc:
        return f"Erreur de calcul: {exc}"


@tool
def format_json(data: str) -> str:
    """Formate une chaîne JSON pour la rendre lisible."""
    try:
        parsed = json.loads(data)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as exc:
        return f"JSON invalide: {exc}"


@tool
def count_words(text: str) -> str:
    """Compte le nombre de mots et de caractères dans un texte."""
    words = len(text.split())
    chars = len(text)
    return f"{words} mots, {chars} caractères"


@tool
def search_web(query: str) -> str:
    """
    Recherche des informations sur le web.
    (Stub – connecte ici ton API de recherche réelle.)
    """
    # TODO: intégrer DuckDuckGo, SerpAPI, Tavily, etc.
    return (
        f"[Résultat fictif pour '{query}'] "
        "Connecte une vraie API dans tools/registry.py → search_web."
    )


# ─────────────────────────────────────────────
#  Registre central
# ─────────────────────────────────────────────

_BUILTIN: Dict[str, BaseTool] = {
    "datetime": get_current_datetime,
    "calculate": calculate,
    "format_json": format_json,
    "count_words": count_words,
    "search_web": search_web,
}


class ToolRegistry:
    """
    Gestionnaire centralisé des outils.

    Usage:
        registry = ToolRegistry()
        registry.register("my_tool", my_tool_fn)
        tools = registry.get(["datetime", "calculate", "my_tool"])
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = dict(_BUILTIN)

    def register(self, name: str, tool_fn: BaseTool) -> None:
        """Enregistre un outil personnalisé."""
        self._tools[name] = tool_fn

    def get(self, names: Optional[List[str]] = None) -> List[BaseTool]:
        """
        Retourne la liste des outils demandés.
        Si names est None ou vide, retourne tous les outils.
        """
        if not names:
            return list(self._tools.values())
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"Outils introuvables dans le registre: {missing}")
        return [self._tools[n] for n in names]

    def list(self) -> List[str]:
        """Retourne les noms de tous les outils disponibles."""
        return list(self._tools.keys())
