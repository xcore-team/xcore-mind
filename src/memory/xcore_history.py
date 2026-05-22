from typing import List
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

class XCoreCacheHistory(BaseChatMessageHistory):
    """
    Historique utilisant l'objet cache natif de XCore.
    """

    def __init__(self, plugin, session_id: str):
        self.plugin = plugin
        self.session_id = f"xmind:history:{session_id}"
        self._messages: List[BaseMessage] = []

    @property
    def messages(self) -> List[BaseMessage]:
        return self._messages

    async def load(self):
        """Charge les messages depuis le cache via self.plugin.cache."""
        try:
            # Utilisation directe de l'objet cache récupéré via get_service
            data = await self.plugin.cache.get(self.session_id)
            if data:
                self._messages = messages_from_dict(data)
        except Exception as e:
            print(f"Erreur chargement cache XCore: {e}")
            self._messages = []

    async def aadd_messages(self, messages: List[BaseMessage]) -> None:
        """Ajoute et sauvegarde dans le cache."""
        self._messages.extend(messages)
        try:
            await self.plugin.cache.set(
                self.session_id, 
                messages_to_dict(self._messages)
            )
        except Exception as e:
            print(f"Erreur sauvegarde cache XCore: {e}")

    def add_messages(self, messages: List[BaseMessage]) -> None:
        self._messages.extend(messages)

    async def aclear(self) -> None:
        """Efface l'historique dans le cache."""
        self._messages = []
        try:
            await self.plugin.cache.delete(self.session_id)
        except Exception as e:
            print(f"Erreur suppression cache XCore: {e}")

    def clear(self) -> None:
        self._messages = []
