from typing import Optional
from langchain_core.language_models import BaseLanguageModel

def create_llm(
    provider: str,
    model: str,
    temperature: float = 0.5,
    api_key: Optional[str] = None,
    **kwargs
) -> BaseLanguageModel:
    """
    Crée une instance de BaseLanguageModel selon le provider.
    """
    provider = provider.lower()
    
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature, **kwargs)
    
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        if kwargs.get("format") == "json" or kwargs.pop("response_format", None) == "json":
             kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatOpenAI(model=model, temperature=temperature, api_key=api_key, **kwargs)
    
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model_name=model, temperature=temperature, api_key=api_key, **kwargs)
    
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key, **kwargs)
    
    else:
        raise ValueError(f"Provider inconnu : {provider}")
