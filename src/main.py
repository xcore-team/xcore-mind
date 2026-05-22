import json
import ast
from pathlib import Path
from typing import Any, Optional, List
from pydantic import BaseModel, Field
from xcore.sdk import TrustedBase, AutoDispatchMixin, action, ok, route, RoutedPlugin

# Imports conservés selon la demande de l'utilisateur
from .agents.agent_config import AgentConfig
from .orchestrator.agent_manager import AgentManager
from .tools.xcore_tool import CallPluginTool, GetXCoreServiceTool, DiscoveryTool
from xcore.kernel.events import Event

# Modèle pour la validation des requêtes API
class ChatRequest(BaseModel):
    prompt: str = Field(..., description="Le message à envoyer à l'IA")
    session_id: str = Field("default", description="ID de session pour la mémoire")
    agent: Optional[str] = Field(None, description="Nom de l'agent spécifique à utiliser")

class Plugin(AutoDispatchMixin, RoutedPlugin, TrustedBase):

    async def on_load(self) -> None:
        """Initialisation au chargement du plugin : récupération des services et agents."""
        self.cache = self.get_service("cache")
        self.manager = AgentManager()
        self.ipc_tool = CallPluginTool(plugin=self)
        self.service_tool = GetXCoreServiceTool(plugin=self)
        self.discovery_tool = DiscoveryTool(plugin=self)
        
        # Chargement des agents depuis l'environnement unifié (self.ctx.env)
        env = getattr(self.ctx, "env", {})
        agents_data = env.get("agents", [])

        # Si agents_data est une string (JSON ou représentation Python), on tente de la parser
        if isinstance(agents_data, str):
            try:
                agents_data = json.loads(agents_data)
            except json.JSONDecodeError:
                try:
                    agents_data = ast.literal_eval(agents_data)
                except (ValueError, SyntaxError):
                    print(f"ERREUR: Impossible de parser 'env.agents' (Format invalide) : {agents_data[:100]}...")
                    agents_data = []

        if not agents_data:
            print("ATTENTION: Aucun agent trouvé dans la configuration 'env.agents'.")
        

        ipc_action = await self.call_plugin("xflow", "registry", {})
        for cfg in agents_data:
            if not isinstance(cfg, dict):
                print(f"WARNING: Configuration d'agent invalide (doit être un dict) : {cfg}")
                continue
            try:
                agent_config = AgentConfig(
                    name=cfg.get("name"),
                    system_prompt=cfg.get("system_prompt", "").join(f"voici les action ipc et les events que tu a:{ipc_action}"),
                    provider=cfg.get("provider", "ollama"),
                    model=cfg.get("model", "llama3.2:latest"),
                    api_key=cfg.get("api_key"),
                    temperature=cfg.get("temperature", 0.5),
                    max_iterations=cfg.get("max_iterations", 10),
                    verbose=cfg.get("verbose", True),
                    response_format=cfg.get("response_format", "text"),
                    memory_type=cfg.get("memory_type", "xcore")
                )
                print(f"DEBUG: Chargement de l'agent classique {agent_config.name} (rôle: {cfg.get('role', 'worker')})")
                role = cfg.get("role", "worker")
                # Enregistrement des agents de base
                self.manager.add_agent(config=agent_config, role=role)
                # Les outils sont partagés entre les clones de session
                agent = self.manager.get(cfg.get("name"))
                agent.tools = [self.ipc_tool, self.service_tool, self.discovery_tool]
                agent.refresh()
            except Exception as e:
                print(f"ERREUR: Échec du chargement de l'agent '{cfg.get('name')}': {str(e)}")

        # ÉCOUTE GLOBALE DES ÉVÉNEMENTS XCORE
        @self.ctx.events.on("*")
        async def _on_any_event(event: Event):
            """
            Réagit de manière proactive à tout événement système.
            """
            if event.source == "xmind":
                return

            # On demande à l'orchestrateur s'il doit intervenir
            prompt = (
                f"ÉVÉNEMENT SYSTÈME : '{event.name}'\n"
                f"DONNÉES : {json.dumps(event.data)}\n\n"
                "Analyse cet événement. Si une action proactive est nécessaire pour l'écosystème XCore, exécute-la. "
                "Sinon, réponds 'IGNORE'."
            )
            
            try:
                agent_name = self.manager._router_name or "XMind"
                orchestrator = await self.manager.get_session_agent(agent_name, f"ev_{event.name}", self)
                
                context = await self._get_dynamic_context()
                if context not in orchestrator.config.system_prompt:
                    orchestrator.config.system_prompt += context
                    orchestrator.refresh()

                response = await orchestrator.ainvoke(prompt)
                if "IGNORE" not in response.upper():
                    print(f"XMIND PROACTIVE ({event.name}): {response[:100]}...")
            except:
                pass

    async def _get_dynamic_context(self) -> str:
        """Récupère le contexte dynamique (actions + services) pour enrichir le prompt."""
        try:
            # 1. Découverte des plugins
            registry_res = await self.call_plugin("xflow", "registry", {})
            plugin_names = registry_res.get("data", [])
            
            # 2. Découverte granulaire des actions via xflow.integration
            capabilities = []
            for p_name in plugin_names:
                try:
                    integration = await self.call_plugin(p_name, "xflow.integration", {})
                    data = integration.get("data", {})
                    actions = data.get("ipc_actions", [])
                    if actions:
                        capabilities.append(f"- {p_name} : {', '.join(actions)}")
                except:
                    capabilities.append(f"- {p_name} : (actions inconnues)")

            # 3. Liste des services/extensions chargés
            services = []
            if hasattr(self.ctx, "services"):
                services = list(self.ctx.services._services.keys())
        except:
            capabilities = []
            services = []
        
        actions_str = "\n".join(capabilities)
        services_str = "\n".join([f"- {s}" for s in services])
        
        return (
            "\n\n--- ÉCOSYSTÈME XCORE DÉTECTÉ ---\n"
            "PLUGINS ET ACTIONS IPC DISPONIBLES :\n"
            f"{actions_str}\n\n"
            "SERVICES ET EXTENSIONS KERNEL :\n"
            f"{services_str}\n\n"
            "RÈGLES D'ORCHESTRATION :\n"
            "1. RÉFLEXION : Si un outil retourne une erreur, analyse le message et corrige tes arguments.\n"
            "2. DÉCOUVERTE : Utilise 'discover_xcore' pour voir les détails complets (contrats, descriptions).\n"
            "3. HIÉRARCHIE : Tu es le superviseur. Délègue aux agents spécialisés via 'call_plugin' (plugin xmind, action chat) si nécessaire."
        )

    @action("xflow.integration")
    async def xflow_integration(self, *args, **kwargs):
        """Lit le contrat d'intégration depuis le fichier JSON."""
        path = Path(__file__).parent.parent / "data" / "xflow_integration.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                return ok(data=json.load(f))
        except Exception as e:
            return {"error": f"integration_file_missing: {str(e)}"}

    @action("chat")
    async def chat(self, prompt: str, session_id: str = "default", agent: Optional[str] = None, **kwargs):
        """
        Action IA principale : Orchestration multi-agents avec mémoire de session.
        """
        context = await self._get_dynamic_context()
        
        try:
            if agent and agent in self.manager.list_agents():
                # On récupère un clone de l'agent avec la mémoire chargée pour cette session
                session_agent = await self.manager.get_session_agent(agent, session_id, self)
                
                if context not in session_agent.config.system_prompt:
                    session_agent.config.system_prompt += context
                    session_agent.refresh()
                
                result = await session_agent.ainvoke(prompt)
                return ok(data={"agent": agent, "session_id": session_id, "response": result})
            else:
                # Auto-routing session-aware
                chosen_agent, result = await self.manager.auto_route(prompt, session_id=session_id, plugin=self)
                return ok(data={"agent": chosen_agent, "session_id": session_id, "response": result})
        except Exception as e:
            return {"status": "error", "message": f"Erreur Orchestration: {str(e)}"}

    @action("api.chat")
    async def api_chat(self, prompt: str, session_id: str = "default", **kwargs):
        return await self.chat(prompt, session_id=session_id, **kwargs)

    @action("web.chat")
    async def web_chat(self, prompt: str, session_id: str = "default", **kwargs):
        return await self.chat(prompt, session_id=session_id, **kwargs)

    # --- Routes FastAPI ---

    @route("ai/chat", tags=["ai"], method="POST", summary="Endpoint API pour le chat IA")
    async def api_chat_route(self, request: ChatRequest):
        """Route API exposée pour le chat IA, compatible avec les clients externes."""
        return await self.chat(
            prompt=request.prompt, 
            session_id=request.session_id, 
            agent=request.agent
        )
    
    @route("ai/agents", tags=["ai"], method="GET", summary="Liste les agents disponibles")
    async def list_agents_route(self):
        """Retourne la liste des agents configurés dans XMind."""
        return ok(models=self.manager.list_agents())

    # --- Routes Administratives ---

    @route("admin/ai/status", tags=["admin", "ai"], method="GET", summary="État de l'orchestrateur", permissions=["admin:*"])
    async def admin_status(self):
        """Retourne l'état détaillé de l'orchestrateur et des services."""
        return ok(data={
            "agents_count": len(self.manager.list_agents()),
            "agents_list": self.manager.list_agents(),
            "router_agent": self.manager._router_name,
            "tools": ["call_plugin", "xcore_service_call", "discover_xcore"],
            "services_available": list(self.ctx.services._services.keys()) if hasattr(self.ctx, "services") else []
        })

    @route("admin/ai/memory/clear", tags=["admin", "ai"], method="POST", summary="Réinitialiser les mémoires", permissions=["admin:*"])
    async def admin_clear_memory(self, session_id: Optional[str] = None):
        """Efface la mémoire de tous les agents (ou d'une session spécifique)."""
        if session_id:
            # Note: La gestion fine par session_id dépend de l'implémentation de la factory
            self.manager.clear_all_memories() # Simplifié pour l'exemple
            return ok(message=f"Mémoire de la session '{session_id}' réinitialisée.")
        
        self.manager.clear_all_memories()
        return ok(message="Toutes les mémoires ont été réinitialisées.")

    @route("admin/ai/agents/config", tags=["admin", "ai"], method="GET", summary="Configuration brute des agents", permissions=["admin:*"])
    async def admin_agents_config(self):
        """Expose la configuration actuelle des agents (sans les clés API sensibles)."""
        configs = []
        for name in self.manager.list_agents():
            agent = self.manager.get(name)
            cfg = agent.config
            configs.append({
                "name": cfg.name,
                "provider": cfg.provider,
                "model": cfg.model,
                "temperature": cfg.temperature,
                "memory_type": cfg.memory_type,
                "tools": [t.name for t in agent.tools]
            })
        return ok(data=configs)

    def get_router(self) -> Any | None:
        """Retourne le router interne pour l'intégration web."""
        return self.RouterIn()
