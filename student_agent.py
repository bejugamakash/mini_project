import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()
genai.configure(api_key=os.getenv("AIzaSyAWk9m_IJ4s_RmnDHIiqn3nbf6a9oYefdc"))

# Initialize the Gemini model
model = genai.GenerativeModel('gemini-1.5-flash')


class StudentAgent:
    def __init__(self, name="StudentAgent"):
        self.name = name

    def greet(self):
        return f"Hello, I am {self.name}, your AI-powered study assistant!"

    def answer(self, prompt):
        # Use Gemini to generate an answer
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"An error occurred while answering: {e}"


def get_response(query: str) -> str:
    agent = StudentAgent()
    return agent.answer(query)


if __name__ == "__main__":
    agent = StudentAgent()
    print(agent.greet())
    print(get_response("What is AI?")) 