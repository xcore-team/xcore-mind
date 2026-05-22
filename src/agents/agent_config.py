from dataclasses import dataclass, field
from typing import List, Optional, Literal


@dataclass
class AgentConfig:
    """
    Configuration complète d'un agent.

    Attributes:
        name         : Identifiant unique de l'agent
        system_prompt: Prompt système définissant son rôle
        provider     : "ollama" | "openai" | "anthropic" | "google"
        model        : Nom du modèle (ex: "llama3.2", "gpt-4o")
        api_key      : Clé API (si requis par le provider)
        temperature  : Créativité (0.0 = déterministe, 1.0 = créatif)
        memory_type  : "buffer" | "window" | "summary" | "none"
        memory_kwargs: Paramètres supplémentaires pour la mémoire (ex: k=5)
        tools        : Noms des outils à activer (voir ToolRegistry)
        max_iterations: Nombre max de boucles ReAct avant abandon
        verbose      : Afficher le raisonnement intermédiaire
    """
    name: str
    system_prompt: str
    provider: Literal["ollama" ,"openai" ,"anthropic" , "google"] = "ollama"
    model: str = "llama3.2:latest"
    api_key: Optional[str] = None
    temperature: float = 0.5
    memory_type: str = "buffer"
    memory_kwargs: dict = field(default_factory=dict)
    tools: List[str] = field(default_factory=list)
    max_iterations: int = 10
    verbose: bool = False
    response_format: str = "text"  # "text" | "json" | "markdown"
