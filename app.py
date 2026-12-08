import gradio as gr;
from src.llm.ollama_client import generate_content

def chat(message, history):
    try:
        response = generate_content(message);
        return response;
    except Exception as error:
        print("Chat Error: ", str(error));
        return f"Sorry, something went wrong: {error}";

interface = gr.ChatInterface(
    fn = chat,
    title = "FundAssist AI",
    description = "AI-powered mutual fund customer support assistant",
    chatbot = gr.Chatbot(height=500),
    textbox = gr.Textbox(
        placeholder = "Ask me about SIP, mutual fund, or transactions...",
        container=False
    )
);

if __name__ == "__main__":
    interface.launch()