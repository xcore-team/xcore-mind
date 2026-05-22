"""
Orchestrateur multi-agents.

Fonctionnalités :
    - Enregistrement d'agents nommés
    - Invocation directe par nom
    - Routage automatique (LLM choisit le meilleur agent)
    - Pipeline séquentiel (résultat d'un agent → entrée du suivant)
    - Broadcast (même prompt vers tous les agents)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..agents.agent_config import AgentConfig
from ..agents.base_agent import BaseAgent
from ..agents.llm_factory import create_llm
from ..memory.factory import create_memory
from ..tools.registry import ToolRegistry



import yaml
from ..agents.smart_agent import SmartAgent

class AgentManager:
    """
    Gestionnaire central des agents.
    """

    def __init__(self, tool_registry: Optional[ToolRegistry] = None, api_key: Optional[str] = None):
        self._agents: Dict[str, Any] = {}
        self._router_name: Optional[str] = None
        self.registry = tool_registry or ToolRegistry()
        self.api_key = api_key

    def load_from_yaml(self, yaml_path: str):
        """Charge les agents depuis un fichier YAML."""
        with open(yaml_path, 'r') as f:
            config_data = yaml.safe_load(f)

        for agent_cfg in config_data.get('agents', []):
            name = agent_cfg['name']
            role = agent_cfg.get('role', 'worker')
            
            if role == "decomposer":
                # Utilise SmartAgent pour la décomposition complexe
                agent = SmartAgent(
                    api_key=self.api_key or agent_cfg.get('api_key'),
                    model=agent_cfg.get('model', 'gpt-4o')
                )
                # Enregistrement des outils (simulés ici pour l'exemple)
                for tool_name in agent_cfg.get('tools', []):
                    # En réalité on irait chercher la fonction dans le registry
                    agent.register_tool(tool_name, lambda **kwargs: f"Résultat de {tool_name}", f"Description de {tool_name}")
                
                self._agents[name] = agent
            else:
                # Fallback sur BaseAgent ou autre
                # (Note: BaseAgent nécessite langchain qui est manquant ici)
                print(f"DEBUG: Chargement de l'agent classique {name} (rôle: {role})")
                # self.add_agent(...) 

        print(f"Succès: {len(self._agents)} agents chargés depuis {yaml_path}")

    # ──────────────────────────────────────────
    #  Enregistrement
    # ──────────────────────────────────────────

    def add_agent(
        self,
        config: AgentConfig,
        memory=None,
        role: str = "worker",
    ) -> BaseAgent:
        # ...
        tools = self.registry.get(config.tools) if config.tools else []

        if memory is None:
            llm_for_memory = create_llm(
                provider=config.provider,
                model=config.model,
                temperature=0,
                api_key=config.api_key
            )
            memory = create_memory(
                memory_type=config.memory_type,
                llm=llm_for_memory,
                **config.memory_kwargs,
            )

        agent = BaseAgent(config=config, tools=tools, memory=memory)
        self._agents[config.name] = agent

        if role in ["router", "orchestrator"]:
            self._router_name = config.name

        return agent

    def register_agent(self, agent: BaseAgent) -> None:
        """Enregistre un agent déjà instancié."""
        self._agents[agent.config.name] = agent

    async def get_session_agent(self, name: str, session_id: str, plugin: Any) -> BaseAgent:
        """Retourne une instance d'agent configurée pour une session spécifique."""
        base_agent = self._get_or_raise(name)
        
        # On crée une nouvelle instance de mémoire pour cette session
        new_memory = create_memory(
            memory_type=base_agent.config.memory_type,
            llm=base_agent._llm,
            plugin=plugin,
            session_id=session_id,
            **base_agent.config.memory_kwargs
        )
        
        # Chargement asynchrone si nécessaire (cas du cache XCore)
        if new_memory and hasattr(new_memory, "chat_history"):
            if hasattr(new_memory.chat_history, "load"):
                await new_memory.chat_history.load()

        # Retourne une copie "thread-safe" (session-safe) de l'agent
        return base_agent.copy_with_memory(new_memory)

    # ──────────────────────────────────────────
    #  Invocations
    # ──────────────────────────────────────────

    def invoke(self, agent_name: str, prompt: str) -> str:
        """Invoque un agent spécifique par son nom."""
        agent = self._get_or_raise(agent_name)
        return agent.invoke(prompt)

    async def ainvoke(self, agent_name: str, prompt: str) -> str:
        """Version asynchrone de invoke."""
        agent = self._get_or_raise(agent_name)
        return await agent.ainvoke(prompt)

    async def auto_route(self, prompt: str, session_id: str = "default", plugin: Any = None) -> Tuple[str, str]:
        """Version asynchrone de auto_route avec support de session."""
        agents = self.list_agents()
        if not agents:
            raise ValueError("Aucun agent disponible dans XMind.")

        if not self._router_name:
            # On prend le premier agent si pas de routeur
            chosen_name = agents[0]
            agent = await self.get_session_agent(chosen_name, session_id, plugin)
            response = await agent.ainvoke(prompt)
            return chosen_name, response

        agent_names = [n for n in agents if n != self._router_name]
        
        if not agent_names:
            # Seul le routeur/orchestrateur est disponible
            chosen_name = self._router_name
        else:
            agents_info = "\n".join(
                f"- {n}: {self._agents[n].config.system_prompt[:80]}..."
                for n in agent_names
            )

            routing_prompt = (
                f"Agents disponibles :\n{agents_info}\n\n"
                f"Requête de l'utilisateur : {prompt}\n\n"
                f"Quel agent est le PLUS approprié pour traiter cette requête ? "
                f"Réponds UNIQUEMENT avec le nom exact de l'agent parmi : {agent_names}."
            )

            router = await self.get_session_agent(self._router_name, session_id, plugin)
            chosen_name_raw = await router.ainvoke(routing_prompt)
            chosen_name = chosen_name_raw.strip().strip('"').strip("'")

            if chosen_name not in self._agents:
                chosen_name = agent_names[0]

        agent = await self.get_session_agent(chosen_name, session_id, plugin)
        response = await agent.ainvoke(prompt)
        return chosen_name, response

    def pipeline(self, prompt: str, agent_names: List[str]) -> List[Tuple[str, str]]:
        """
        Pipeline séquentiel : chaque agent reçoit le résultat du précédent.

        Args:
            prompt      : Prompt initial
            agent_names : Ordre d'exécution des agents

        Returns:
            Liste de (nom_agent, réponse) dans l'ordre d'exécution.
        """
        results: List[Tuple[str, str]] = []
        current_input = prompt

        for name in agent_names:
            agent = self._get_or_raise(name)
            output = agent.invoke(current_input)
            results.append((name, output))
            current_input = output  # sortie → entrée suivante

        return results

    def broadcast(self, prompt: str) -> Dict[str, str]:
        """
        Envoie le même prompt à tous les agents workers.

        Returns:
            Dict {nom_agent: réponse}
        """
        return {
            name: agent.invoke(prompt)
            for name, agent in self._agents.items()
            if name != self._router_name
        }

    # ──────────────────────────────────────────
    #  Utilitaires
    # ──────────────────────────────────────────

    def get(self, name: str) -> BaseAgent:
        return self._get_or_raise(name)

    def list_agents(self) -> List[str]:
        return list(self._agents.keys())

    def clear_all_memories(self) -> None:
        """Réinitialise la mémoire de tous les agents."""
        for agent in self._agents.values():
            agent.clear_memory()

    def _get_or_raise(self, name: str) -> BaseAgent:
        if name not in self._agents:
            raise KeyError(
                f"Agent '{name}' introuvable. "
                f"Agents disponibles : {list(self._agents.keys())}"
            )
        return self._agents[name]

    def __repr__(self) -> str:
        lines = [f"<AgentManager agents={self.list_agents()} router={self._router_name!r}>"]
        for name, agent in self._agents.items():
            lines.append(f"  {agent}")
        return "\n".join(lines)
