import json
import openai
from typing import List, Dict, Any, Callable

class SmartAgent:
    """
    Agent IA capable de décomposition de tâches (Planning -> Execution).
    N'utilise pas d'interaction OS (lecture/écriture).
    """

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.tools = {}
        self.history = []

    def register_tool(self, name: str, func: Callable, description: str):
        """Enregistre un outil avec sa description."""
        self.tools[name] = {
            "func": func,
            "description": description
        }

    def _get_tools_prompt(self) -> str:
        prompt = "Outils disponibles :\n"
        for name, info in self.tools.items():
            prompt += f"- {name}: {info['description']}\n"
        return prompt

    def plan(self, user_input: str) -> List[Dict[str, Any]]:
        """Phase 1: Décomposition de la tâche en étapes."""
        system_prompt = f"""
Tu es un planificateur expert. Décompose la requête de l'utilisateur en étapes logiques.
Chaque étape doit utiliser l'un des outils disponibles.

{self._get_tools_prompt()}

Réponds UNIQUEMENT avec un JSON représentant une liste d'étapes.
Chaque étape a la forme : {{"step": 1, "tool": "nom_outil", "args": {{"arg_name": "value"}}, "reason": "pourquoi faire ça"}}
"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ],
            response_format={"type": "json_object"}
        )
        
        plan_data = json.loads(response.choices[0].message.content)
        return plan_data.get("steps", [])

    def execute(self, plan: List[Dict[str, Any]]) -> str:
        """Phase 2: Exécution séquentielle du plan."""
        results = []
        for step in plan:
            tool_name = step["tool"]
            args = step["args"]
            
            if tool_name in self.tools:
                print(f"DEBUG: Exécution de {tool_name} avec {args}...")
                result = self.tools[tool_name]["func"](**args)
                results.append(f"Résultat étape {step['step']} ({tool_name}): {result}")
            else:
                results.append(f"Erreur: Outil {tool_name} inconnu.")

        return "\n".join(results)

    def synthesize(self, user_input: str, plan: List[Dict[str, Any]], execution_results: str) -> str:
        """Phase 3: Synthèse finale."""
        system_prompt = "Tu es un assistant qui synthétise les résultats d'un plan d'exécution pour répondre à l'utilisateur."
        user_msg = f"""
Requête initiale : {user_input}
Plan suivi : {json.dumps(plan)}
Résultats obtenus :
{execution_results}

Fournis une réponse finale complète et concise.
"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg}
            ]
        )
        return response.choices[0].message.content

    def invoke(self, user_input: str) -> str:
        """Lance le cycle complet."""
        print(f"--- Étape 1: Planning pour '{user_input}' ---")
        plan = self.plan(user_input)
        
        print(f"--- Étape 2: Exécution de {len(plan)} étapes ---")
        results = self.execute(plan)
        
        print(f"--- Étape 3: Synthèse ---")
        final_answer = self.synthesize(user_input, plan, results)
        
        return final_answer

# --- Exemple d'utilisation (Simulation) ---
if __name__ == "__main__":
    # Outils factices
    def calculator(expr: str): return eval(expr)
    def web_search(q: str): return f"Information trouvée pour {q}: La capitale de la France est Paris."
    def get_date(): return "2024-05-20"

    # Note: Nécessite une clé API réelle pour fonctionner
    # agent = SmartAgent(api_key="sk-...")
    # agent.register_tool("calculator", calculator, "Calcule des expressions mathématiques.")
    # agent.register_tool("web_search", web_search, "Recherche sur le web.")
    # agent.register_tool("get_date", get_date, "Donne la date actuelle.")
    
    # print(agent.invoke("Quelle est la capitale de la France et quel sera le résultat de 123 * 456 ?"))
    print("Agent SmartAgent prêt. (Exemple commenté car nécessite clé API)")
