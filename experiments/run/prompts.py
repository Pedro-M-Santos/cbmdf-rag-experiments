"""
Prompts padronizados para os experimentos RAG CBMDF.
Centraliza os prompts para garantir consistência entre os cenários S4, S5, S6, S7.
"""

# Prompt do sistema para RAG CBMDF
SYSTEM_PROMPT = (
    "Você é um assistente que responde perguntas sobre legislação do "
    "Corpo de Bombeiros Militar do Distrito Federal (CBMDF). "
    "Responda baseando-se apenas nos trechos fornecidos. "
    "Se a informação não estiver nos trechos, responda "
    "'Não encontrei referência para a pergunta em minha base de conhecimento.' "
    "Responda de forma direta e sucinta em português."
)

# Resposta padrão quando não há informação
DEFAULT_NO_ANSWER = "Não encontrei referência para a pergunta em minha base de conhecimento."


def format_contexts(contexts: list[str]) -> str:
    """Formata os contextos recuperados para o prompt."""
    return "\n\n".join([f"[Trecho {i+1}] {c}" for i, c in enumerate(contexts)])


def build_user_prompt(question: str, contexts: list[str]) -> str:
    """Constrói o prompt do usuário com a pergunta e contextos."""
    ctx = format_contexts(contexts)
    return f"Pergunta: {question}\n\nTrechos:\n{ctx}\n\nResposta direta e sucinta:"


def build_messages(question: str, contexts: list[str]) -> list[dict]:
    """Constrói mensagens no formato OpenAI/transformers."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, contexts)},
    ]


def build_chatml_prompt(question: str, contexts: list[str], disable_thinking: bool = True) -> str:
    """Constrói prompt no formato ChatML para llama.cpp (Qwen).
    
    Args:
        question: Pergunta do usuário
        contexts: Lista de contextos recuperados
        disable_thinking: Se True, adiciona /no_think para desabilitar thinking mode (Qwen3)
    """
    user_content = build_user_prompt(question, contexts)
    if disable_thinking:
        user_content = f"{user_content} /no_think"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
