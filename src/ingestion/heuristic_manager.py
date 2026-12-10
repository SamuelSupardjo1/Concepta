import json
import os

class HeuristicManager:
    """
    Manages loading and providing heuristic rules from a configuration file.
    This allows updating keywords without touching core code.
    """

    def __init__(self, config_path: str = None):
        if not config_path:
            # Resolves repository root from src/ingestion/
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_path = os.path.join(base_dir, "config", "heuristics.json")
            if not os.path.exists(config_path):
                # Fallback check
                alt_path = os.path.join(base_dir, "src", "config", "heuristics.json")
                if os.path.exists(alt_path):
                    config_path = alt_path
            
        self.config_path = config_path
        self.rules = self._load_rules()

    def _load_rules(self) -> dict:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Heuristics config not found at {self.config_path}")
            
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def code_markers(self) -> set:
        return set(self.rules.get("code_markers", []))

    @property
    def activity_markers(self) -> set:
        return set(self.rules.get("activity_markers", []))

    @property
    def question_markers(self) -> set:
        return set(self.rules.get("question_markers", []))

    @property
    def structure_markers(self) -> set:
        return set(self.rules.get("structure_markers", []))

    @property
    def noise_exact(self) -> set:
        return set(self.rules.get("noise_exact", []))

    @property
    def noise_patterns(self) -> list:
        return self.rules.get("noise_patterns", [])

    @property
    def explanation_indicators(self) -> list:
        return self.rules.get("explanation_indicators", [])

    @property
    def programming_keywords(self) -> list:
        return self.rules.get("programming_keywords", [])
