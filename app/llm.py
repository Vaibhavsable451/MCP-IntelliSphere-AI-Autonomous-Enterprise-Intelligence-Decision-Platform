"""Unified LLM gateway: Groq (openai/gpt-oss-120b) -> Google Gemini -> OpenAI, with automatic fallback."""
from __future__ import annotations
from .config import get_settings


class LLMUnavailable(RuntimeError):
    pass


class LLM:
    def __init__(self):
        self.s = get_settings()
        keys = {"groq": self.s.groq_key, "google": self.s.google_key, "openai": self.s.openai_key}
        order = [p.strip() for p in self.s.llm_priority.split(",") if p.strip()]
        self.providers = [p for p in order if keys.get(p)]

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def chat(self, prompt: str, system: str = "You are IntelliSphere AI, a precise enterprise analytics assistant.",
             temperature: float = 0.2, json_mode: bool = False) -> str:
        if not self.providers:
            raise LLMUnavailable("No LLM API key configured. Add GROQ_API_KEY / GOOGLE_API_KEY / OPENAI_API_KEY to .env")
        errors = []
        for p in self.providers:
            try:
                return getattr(self, f"_{p}")(prompt, system, temperature, json_mode)
            except Exception as e:  # fall through to next provider
                errors.append(f"{p}: {e}")
        raise LLMUnavailable("All providers failed -> " + " | ".join(errors))

    def _groq(self, prompt, system, temperature, json_mode):
        from groq import Groq
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = Groq(api_key=self.s.groq_key).chat.completions.create(
            model=self.s.groq_model, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}], **kw)
        return r.choices[0].message.content

    def _google(self, prompt, system, temperature, json_mode):
        from google import genai
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                          response_mime_type="application/json" if json_mode else None)
        r = genai.Client(api_key=self.s.google_key).models.generate_content(
            model=self.s.google_model, contents=prompt, config=cfg)
        return r.text

    def _openai(self, prompt, system, temperature, json_mode):
        from openai import OpenAI
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = OpenAI(api_key=self.s.openai_key).chat.completions.create(
            model=self.s.openai_model, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}], **kw)
        return r.choices[0].message.content
