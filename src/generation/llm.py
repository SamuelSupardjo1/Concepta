import json
import logging
import requests

from src.config import (
    LLM_MODEL,
    LLM_BASE_URL,
    LLM_TIMEOUT,
    LLM_TEMPERATURE,
    LLM_NUM_PREDICT,
    LLM_REPEAT_PENALTY,
    LLM_REPEAT_LAST_N,
    LLM_TOP_P,
    LLM_KEEP_ALIVE,
)

logger = logging.getLogger(__name__)


class OllamaLLM:
    """
    Ollama LLM wrapper for the Intelligent Learning Assistant.

    Uses a local Ollama server and generates an answer from
    the provided grounded prompt.

    The generation configuration is intentionally conservative
    because the assistant must produce concise, lesson-grounded
    answers rather than creative responses.
    """

    def __init__(
        self,
        model: str = LLM_MODEL,
        base_url: str = LLM_BASE_URL,
        timeout: int = LLM_TIMEOUT,
        temperature: float = LLM_TEMPERATURE,
        num_predict: int = LLM_NUM_PREDICT,
        repeat_penalty: float = LLM_REPEAT_PENALTY,
        repeat_last_n: int = LLM_REPEAT_LAST_N,
        top_p: float = LLM_TOP_P,
    ) -> None:

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.num_predict = num_predict
        self.repeat_penalty = repeat_penalty
        self.repeat_last_n = repeat_last_n
        self.top_p = top_p

    def health_check(self) -> bool:
        """
        Verify connection to Ollama server.
        Returns True if server is reachable, False otherwise.
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def generate(self, prompt: str) -> str:

        if not prompt or not prompt.strip():
            return ""

        logger.debug("LLM generation started | model=%s | prompt_len=%d", self.model, len(prompt))

        try:
            options = {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "repeat_penalty": self.repeat_penalty,
                "repeat_last_n": self.repeat_last_n,
            }
            if self.top_p is not None:
                options["top_p"] = self.top_p

            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": options,
                    "keep_alive": LLM_KEEP_ALIVE,
                },
                timeout=self.timeout,
            )

            logger.debug("Ollama HTTP status: %d", response.status_code)
            response.raise_for_status()

            data = response.json()
            answer = data.get("response", "")

            logger.debug("LLM generation completed | answer_len=%d", len(answer))
            return answer.strip()

        except requests.exceptions.Timeout:
            logger.warning("Ollama request timed out.")
            return "Maaf, server AI tidak merespons. Coba lagi beberapa saat."

        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Run: ollama serve")
            return "Maaf, server AI sedang offline. Pastikan Ollama telah dijalankan."

        except requests.exceptions.RequestException as error:
            logger.error("Ollama request failed: %s", error)
            return f"Maaf, terjadi kesalahan pada koneksi AI: {error}"

        except Exception as error:
            logger.exception("Unexpected LLM error: %s", error)
            return "Maaf, terjadi kesalahan terduga pada server AI."

    def generate_stream(self, prompt: str):
        """
        Stream generated tokens from Ollama server.
        Yields token strings chunk-by-chunk for real-time display.
        """
        if not prompt or not prompt.strip():
            return

        logger.debug("LLM streaming generation started | model=%s", self.model)

        try:
            options = {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "repeat_penalty": self.repeat_penalty,
                "repeat_last_n": self.repeat_last_n,
            }
            if self.top_p is not None:
                options["top_p"] = self.top_p

            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                    "options": options,
                    "keep_alive": LLM_KEEP_ALIVE,
                },
                stream=True,
                timeout=self.timeout,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break

        except requests.exceptions.Timeout:
            logger.warning("Ollama streaming request timed out.")
            yield " Maaf, server AI tidak merespons (timeout)."
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama.")
            yield " Maaf, server AI sedang offline. Pastikan Ollama telah dijalankan."
        except Exception as error:
            logger.exception("Unexpected LLM streaming error: %s", error)
            yield f" Maaf, terjadi kesalahan: {error}"
