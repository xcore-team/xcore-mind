from typing import Any, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class CallPluginInput(BaseModel):
    plugin_name: str = Field(description="Nom du plugin à appeler")
    action: str = Field(description="Action IPC à exécuter")
    payload: Optional[dict] = Field(default=None, description="Données à envoyer à l'action")

class CallPluginTool(BaseTool):
    name: str = "call_plugin"
    description: str = (
        "Exécute une action IPC sur un plugin du système XCore. "
        "Utilise cet outil pour interagir avec les autres composants du système (xauth, xstock, etc.)."
    )
    args_schema: Type[BaseModel] = CallPluginInput
    plugin: Any = Field(exclude=True) # Référence vers l'instance Plugin de XCore

    def _run(self, plugin_name: str, action: str, payload: Optional[dict] = None) -> dict:
        raise NotImplementedError("Utilisez la version asynchrone _arun")

    async def _arun(self, plugin_name: str, action: str, payload: Optional[dict] = None) -> dict:
        """Exécution asynchrone de l'appel IPC."""
        try:
            result = await self.plugin.call_plugin(
                plugin_name=plugin_name,
                action=action,
                payload=payload
            )
            return result
        except Exception as e:
            return {"status": "error", "message": str(e)}


class GetXCoreServiceInput(BaseModel):
    service_name: str = Field(description="Nom du service (ex: 'db', 'cache') ou de l'extension (ex: 'ext.email')")
    method: str = Field(description="Nom de la méthode à appeler sur le service")
    args: Optional[list] = Field(default_factory=list, description="Arguments positionnels")
    kwargs: Optional[dict] = Field(default_factory=dict, description="Arguments nommés")

class GetXCoreServiceTool(BaseTool):
    name: str = "xcore_service_call"
    description: str = (
        "Interagit directement avec un service XCore (db, cache) ou une extension (ext.email, ext.web_socket, ext.pubsub). "
        "Permet d'envoyer des emails, gérer le cache, ou publier sur le pubsub. "
        "IMPORTANT : Si l'appel échoue, analyse l'erreur et tente de corriger tes arguments."
    )
    args_schema: Type[BaseModel] = GetXCoreServiceInput
    plugin: Any = Field(exclude=True)

    def _run(self, service_name: str, method: str, args: Optional[list] = None, kwargs: Optional[dict] = None) -> Any:
        raise NotImplementedError("Utilisez la version asynchrone _arun")

    async def _arun(self, service_name: str, method: str, args: Optional[list] = None, kwargs: Optional[dict] = None) -> Any:
        try:
            service = self.plugin.get_service(service_name)
            if not service:
                # Tentative d'auto-découverte si le nom est mal formé (ex: 'email' au lieu de 'ext.email')
                if not service_name.startswith("ext."):
                    service = self.plugin.get_service(f"ext.{service_name}")
                
                if not service:
                    return {"status": "error", "message": f"Service '{service_name}' introuvable. Vérifie le nom dans le manifeste system."}
            
            attr = getattr(service, method, None)
            if not attr:
                available_methods = [m for m in dir(service) if not m.startswith("_")]
                return {
                    "status": "error", 
                    "message": f"Méthode '{method}' introuvable sur le service '{service_name}'.",
                    "available_methods": available_methods
                }
            
            import inspect
            if inspect.iscoroutinefunction(attr):
                result = await attr(*(args or []), **(kwargs or {}))
            else:
                result = attr(*(args or []), **(kwargs or {}))
            
            return {"status": "success", "result": result}
        except Exception as e:
            # Feedback détaillé pour la boucle de réflexion
            return {
                "status": "error", 
                "type": type(e).__name__,
                "message": str(e),
                "hint": "Analyse les arguments envoyés et compare avec la signature de la méthode."
            }


class DiscoveryTool(BaseTool):
    name: str = "discover_xcore"
    description: str = (
        "Découvre dynamiquement tous les plugins, actions IPC, services et extensions chargés dans XCore. "
        "Utilise cet outil au début d'une tâche complexe pour connaître tes capacités réelles."
    )
    plugin: Any = Field(exclude=True)

    def _run(self) -> dict:
        raise NotImplementedError("Utilisez la version asynchrone _arun")

    async def _arun(self) -> dict:
        try:
            # 1. Découverte des plugins via le registre xflow
            registry_res = await self.plugin.call_plugin("xflow", "registry", {})
            plugin_names = registry_res.get("data", [])
            
            # 2. Récupération granulaire des actions IPC via xflow.integration
            all_capabilities = {}
            for p_name in plugin_names:
                try:
                    # On demande le contrat d'intégration de chaque plugin
                    integration = await self.plugin.call_plugin(p_name, "xflow.integration", {})
                    data = integration.get("data", {})
                    all_capabilities[p_name] = {
                        "actions": data.get("ipc_actions", []),
                        "events_emitted": data.get("events", {}).get("emits", []),
                        "description": data.get("description", "")
                    }
                except:
                    all_capabilities[p_name] = {"actions": ["* (unknown)"], "note": "Contrat d'intégration non disponible"}

            # 3. Découverte des services/extensions via le kernel
            kernel_services = []
            if hasattr(self.plugin.ctx, "services"):
                kernel_services = list(self.plugin.ctx.services._services.keys())

            return {
                "status": "success",
                "plugins_capabilities": all_capabilities,
                "kernel_services": kernel_services,
                "instruction": "Pour appeler une action, utilise call_plugin(plugin_name, action, payload)."
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
