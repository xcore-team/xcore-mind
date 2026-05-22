"""
Fabrique de mémoires LangChain.

Types disponibles:
    buffer  → ConversationBufferMemory  (tout l'historique)
    window  → ConversationBufferWindowMemory (derniers k échanges)
    summary → ConversationSummaryMemory (résumé glissant, nécessite un LLM)
    xcore   → XCoreCacheHistory (stockage dans le cache partagé via IPC)
    none    → pas de mémoire (stateless)
"""
from typing import Any, Literal, Optional

from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)
from langchain_core.language_models import BaseLanguageModel


def create_memory(
    memory_type: str = 'buffer',
    llm: Optional[BaseLanguageModel] = None,
    plugin: Any = None,
    session_id: Optional[str] = None,
    **kwargs,
):
    """
    Crée une instance de mémoire selon le type demandé.
    """
    if memory_type == "none":
        return None

    common = {"return_messages": True, "memory_key": "chat_history"}

    if memory_type == "xcore":
        from .xcore_history import XCoreCacheHistory
        if not plugin or not session_id:
            # Permet l'initialisation des agents de base sans session
            return None
        
        chat_history = XCoreCacheHistory(plugin=plugin, session_id=session_id)
        return ConversationBufferMemory(**common, chat_history=chat_history, **kwargs)

    if memory_type == "buffer":
        return ConversationBufferMemory(**common, **kwargs)

    if memory_type == "window":
        k = kwargs.pop("k", 5)
        return ConversationBufferWindowMemory(k=k, **common, **kwargs)

    if memory_type == "summary":
        if llm is None:
            raise ValueError("memory_type='summary' nécessite un LLM.")
        return ConversationSummaryMemory(llm=llm, **common, **kwargs)

    raise ValueError(f"memory_type inconnu: '{memory_type}'")
