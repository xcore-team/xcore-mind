"""
Agent de base avec support outils (ReAct) + mémoire configurable.
"""
from typing import List, Optional

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool
from .agent_config import AgentConfig
from .llm_factory import create_llm
from ..memory import create_memory

# ─────────────────────────────────────────────
#  Template ReAct (FR)
# ─────────────────────────────────────────────

_REACT_TEMPLATE = """\
Tu es {agent_name}.
{system_prompt}

Tu as accès aux outils suivants :
{tools}

Respecte STRICTEMENT ce format de réponse :

Question: la question posée
Thought: réfléchis à ce que tu dois faire. Si tu peux répondre directement sans outil, fais-le.
Action: l'outil à utiliser (doit être l'un de [{tool_names}]). Laisse vide si aucun outil n'est nécessaire.
Action Input: les arguments de l'outil au format JSON (ex: {{"arg": "val"}}). Laisse vide si pas d'outil.
Observation: résultat de l'outil
... (répète Thought / Action / Action Input / Observation autant que nécessaire)
Thought: je connais maintenant la réponse finale
Final Answer: ta réponse finale, adressée directement à l'utilisateur.

IMPORTANT : 
- Si la question est une simple salutation ou ne nécessite pas d'action technique, n'utilise PAS d'outil et réponds directement dans 'Final Answer'.
- N'invente pas d'outils ou d'actions qui ne sont pas listés ci-dessus.

Historique de conversation :
{chat_history}

Question: {input}
Thought: {agent_scratchpad}\
"""

# Template simple (sans outils)
_SIMPLE_TEMPLATE = """\
Tu es {agent_name}.
{system_prompt}

Historique de conversation :
{chat_history}

Humain : {input}
Assistant :\
"""


class BaseAgent:
    """
    Agent Ollama avec outils et mémoire.

    Args:
        config  : Configuration de l'agent (AgentConfig)
        tools   : Liste d'instances BaseTool déjà résolues
        memory  : Instance de mémoire (ou None pour stateless)
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: Optional[List[BaseTool]] = None,
        memory=None,
    ):
        self.config = config
        self.tools: List[BaseTool] = tools or []
        self.memory = memory
        self._llm: Optional[BaseLanguageModel] = None
        self._executor: Optional[AgentExecutor] = None
        self._build()

    # ──────────────────────────────────────────
    #  Construction interne
    # ──────────────────────────────────────────

    def _build(self) -> None:
        llm_kwargs = {}
        if self.config.response_format == "json":
            # Certains providers supportent le format natif
            if self.config.provider in ["openai", "ollama"]:
                llm_kwargs["format"] = "json" if self.config.provider == "ollama" else None
                # Pour OpenAI c'est souvent via model_kwargs ou bind

        self._llm = create_llm(
            provider=self.config.provider,
            model=self.config.model,
            temperature=self.config.temperature,
            api_key=self.config.api_key,
            **llm_kwargs
        )

        # Injection du format dans le system prompt si nécessaire
        if self.config.response_format != "text":
            format_instruction = f"Tu DOIS répondre EXCLUSIVEMENT au format {self.config.response_format.upper()}."
            if self.config.response_format == "json":
                format_instruction += " Assure-toi que le JSON est valide et bien formé."
            
            if format_instruction not in self.config.system_prompt:
                self.config.system_prompt += f"\n{format_instruction}"

        # Résout la mémoire si pas encore fournie
        if self.memory is None:
            self.memory = create_memory(
                memory_type=self.config.memory_type,
                llm=self._llm,
                **self.config.memory_kwargs,
            )

        if self.tools:
            self._build_react_executor()

    def _build_react_executor(self) -> None:
        prompt = PromptTemplate(
            input_variables=["input", "agent_scratchpad", "chat_history", "tools", "tool_names"],
            template=_REACT_TEMPLATE,
        ).partial(
            agent_name=self.config.name,
            system_prompt=self.config.system_prompt,
        )

        agent = create_react_agent(self._llm, self.tools, prompt)

        executor_kwargs = dict(
            agent=agent,
            tools=self.tools,
            verbose=self.config.verbose,
            max_iterations=self.config.max_iterations,
            handle_parsing_errors=True,
        )
        if self.memory:
            executor_kwargs["memory"] = self.memory

        self._executor = AgentExecutor(**executor_kwargs)

    # ──────────────────────────────────────────
    #  Interface publique
    # ──────────────────────────────────────────

    def copy_with_memory(self, memory) -> 'BaseAgent':
        """Crée une copie de l'agent avec une nouvelle instance de mémoire."""
        from dataclasses import replace
        new_config = replace(self.config)
        new_agent = BaseAgent(
            config=new_config,
            tools=self.tools,
            memory=memory
        )
        return new_agent

    def refresh(self) -> None:
        """Reconstruit l'exécuteur (utile si le system_prompt a changé)."""
        if self.tools:
            self._build_react_executor()

    def invoke(self, prompt: str) -> str:
        """Lance l'agent sur un prompt. Gère automatiquement la mémoire."""
        if self._executor:
            result = self._executor.invoke({"input": prompt})
            return result.get("output", "")

        return self._invoke_simple(prompt)

    async def ainvoke(self, prompt: str) -> str:
        """Version asynchrone de invoke."""
        if self._executor:
            result = await self._executor.ainvoke({"input": prompt})
            return result.get("output", "")

        return await self._ainvoke_simple(prompt)

    def _invoke_simple(self, prompt: str) -> str:
        """Invocation sans outils, avec mémoire manuelle."""
        messages = [
            SystemMessage(content=f"Tu es {self.config.name}. {self.config.system_prompt}")
        ]

        # Injecte l'historique
        if self.memory:
            for msg in self.memory.chat_memory.messages:
                messages.append(msg)

        messages.append(HumanMessage(content=prompt))
        response = self._llm.invoke(messages)

        # Sauvegarde dans la mémoire
        if self.memory:
            self.memory.chat_memory.add_user_message(prompt)
            self.memory.chat_memory.add_ai_message(response.content)

        return response.content

    async def _ainvoke_simple(self, prompt: str) -> str:
        """Invocation asynchrone sans outils."""
        messages = [
            SystemMessage(content=f"Tu es {self.config.name}. {self.config.system_prompt}")
        ]

        if self.memory:
            for msg in self.memory.chat_memory.messages:
                messages.append(msg)

        messages.append(HumanMessage(content=prompt))
        response = await self._llm.ainvoke(messages)

        if self.memory:
            self.memory.chat_memory.add_user_message(prompt)
            self.memory.chat_memory.add_ai_message(response.content)

        return response.content

    def clear_memory(self) -> None:
        """Réinitialise la mémoire de l'agent."""
        if self.memory:
            self.memory.clear()

    def get_history(self) -> list:
        """Retourne l'historique brut des messages."""
        if self.memory:
            return self.memory.chat_memory.messages
        return []

    def __repr__(self) -> str:
        tools_str = ", ".join(t.name for t in self.tools) or "aucun"
        return (
            f"<BaseAgent name={self.config.name!r} "
            f"model={self.config.model!r} "
            f"memory={self.config.memory_type!r} "
            f"tools=[{tools_str}]>"
        )
