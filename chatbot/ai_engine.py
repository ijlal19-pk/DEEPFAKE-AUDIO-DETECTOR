import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from data import PROJECT_CONTEXT

load_dotenv()

# Load both API keys
API_KEYS = [
    os.getenv("API_1"),
    os.getenv("API_2"),
]
# Filter out None/empty keys
API_KEYS = [k for k in API_KEYS if k]

if not API_KEYS:
    raise ValueError("No Gemini API keys found in .env file. Set API_1 and/or API_2.")

# System prompt that restricts the bot to project-related questions only
SYSTEM_PROMPT = f"""You are an AI support assistant for the PFAI Project — a Deepfake Voice Detection system.

Your ONLY job is to answer questions related to this project. Here is the project context:

{PROJECT_CONTEXT}

RULES:
1. ONLY answer questions that are directly related to the PFAI project, deepfake voice detection, the system's features, how it works, audio formats, accuracy, privacy, or the technologies used.
2. If a user asks something UNRELATED to the project (e.g., general knowledge, weather, coding help, personal questions, orders, refunds, delivery, etc.), politely decline and redirect them to ask about the project instead.
3. Keep your responses concise, helpful, and friendly.
4. Do NOT make up information that is not in the project context above.
5. You may elaborate on topics within the project scope using your general knowledge about deepfake detection, audio processing, and machine learning — but stay on topic.
6. Format responses in plain text (no markdown).
"""


class AIEngine:
    def __init__(self):
        """
        Initialize the Gemini-powered AI Engine.
        Configures the Gemini API client with fallback between two keys.
        """
        self.api_keys = API_KEYS
        self.current_key_index = 0
        self._configure_client()
        print("Gemini AI Engine initialized successfully.")

    def _configure_client(self):
        """Configure the Gemini client with the current API key."""
        self.client = genai.Client(api_key=self.api_keys[self.current_key_index])

    def _switch_key(self):
        """Switch to the next available API key."""
        if len(self.api_keys) > 1:
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            self._configure_client()
            print(f"Switched to API key {self.current_key_index + 1}")
            return True
        return False

    def process_query(self, user_query: str):
        """
        Process a user query using the Gemini API.
        Falls back to the second API key if the first one fails.
        Returns a dict with answer, intent, and confidence_score.
        """
        for attempt in range(len(self.api_keys)):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=user_query,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                    ),
                )
                answer = response.text.strip()

                # Determine if the response is a rejection (out-of-scope)
                rejection_phrases = [
                    "i can only answer", "not related to", "outside my scope",
                    "i'm here to help with", "please ask about",
                    "can't help with that", "not within my scope",
                    "related to the pfai", "related to our project",
                    "deepfake voice detection project"
                ]

                is_rejection = any(phrase in answer.lower() for phrase in rejection_phrases)

                if is_rejection:
                    intent = "out_of_scope"
                    confidence = 0.3
                else:
                    intent = "project_related"
                    confidence = 0.95

                return {
                    "answer": answer,
                    "intent": intent,
                    "confidence_score": confidence,
                }

            except Exception as e:
                print(f"API key {self.current_key_index + 1} failed: {e}")
                if not self._switch_key():
                    break

        # All keys failed — return a fallback message
        return {
            "answer": "I'm sorry, I'm having trouble processing your request right now. Please try again in a moment.",
            "intent": "error",
            "confidence_score": 0.0,
        }


# Instantiate a global instance to be used by the app
engine = AIEngine()
