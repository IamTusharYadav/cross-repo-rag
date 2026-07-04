from typing import List, Tuple
import tiktoken
from src.retriever.models import RetrievedDocument


class PromptBuilder:
    def __init__(self, max_context_tokens: int = 4000):
        self.max_context_tokens = max_context_tokens
        # using cl100k_base as a universal standard approximation
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def build_system_instruction(self) -> str:
        return (
            "You are a Principal Software Architect detailing technical solutions.\n"
            "Analyze the verified context snippets carefully. Answer the request strictly using verified source components.\n\n"
            "CRITICAL RULES:\n"
            "- For every technical claim, cite the repository and file it belongs to inline.\n"
            "- If multiple files contribute, explain their relationship.\n"
            "- If context is insufficient, explicitly state that in the 'limitations' field.\n"
            "- Never infer or hallucinate missing implementations.\n\n"
            "STRICT OUTPUT FORMAT RULES:\n"
            "- You MUST return your output ENTIRELY as a single valid JSON object matching the template below.\n"
            "- Do not wrap the JSON object inside markdown code blocks, and do not add any conversational text before or after the JSON.\n"
            '- You MUST use exactly these three top-level keys: "answer", "supporting_symbols", and "limitations".\n'
            "- DO NOT create custom top-level keys based on the topic (e.g., do NOT use keys like 'installation', 'basic_usage', or 'type'). All code blocks, explanations, and configurations must go inside the single string value of the \"answer\" field.\n\n"
            "REQUIRED JSON SCHEMA STRUCTURE TEMPLATE:\n"
            "{\n"
            '  "answer": "Clear architectural solution markdown detailing the implementation, setup instructions, and inline file path citations.",\n'
            '  "supporting_symbols": ["list", "of", "exact", "function_or_class_names", "explicitly", "discussed"],\n'
            '  "limitations": ["List of specific details missing from the context to fully answer the query, or an empty list if context is sufficient."]\n'
            "}"
        )

    def build_context(
        self, query: str, documents: List[RetrievedDocument]
    ) -> Tuple[str, List[RetrievedDocument], int]:
        """
        Builds the prompt string within the token budget.
        Returns the formatted string, the subset of documents actually used, and the token count.
        """
        system_prompt = self.build_system_instruction()
        base_tokens = len(
            self.tokenizer.encode(
                system_prompt
                + "\nVERIFIED CODEBASE CONTEXT:\n\n\nUSER REQUEST:\n"
                + query
            )
        )

        available_tokens = self.max_context_tokens - base_tokens

        context_blocks = []
        used_documents = []
        current_tokens = 0

        for idx, doc in enumerate(documents, start=1):
            block = (
                f"[{idx}] Source Reference File: {doc.file_path} ({doc.language})\n"
                f"Repository Domain: {doc.repo} | Context Element: {doc.symbol_name or 'Global Block'}\n"
                f"Lines: {doc.start_line or '?'}-{doc.end_line or '?'}\n"
                f"Source Content:\n{doc.chunk_text}\n"
                f"----------------------------------------\n"
            )

            block_tokens = len(self.tokenizer.encode(block))
            if current_tokens + block_tokens > available_tokens:
                break  # Token budget exceeded, stop appending context

            context_blocks.append(block)
            used_documents.append(doc)
            current_tokens += block_tokens

        flat_context = "".join(context_blocks)
        user_msg = f"VERIFIED CODEBASE CONTEXT:\n{flat_context}\nUSER REQUEST:\n{query}"

        total_prompt_tokens = base_tokens + current_tokens
        return user_msg, used_documents, total_prompt_tokens
