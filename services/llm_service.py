# services/llm_service.py
from langchain.llms import HuggingFaceHub
from langchain.chat_models import ChatHuggingFace
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import settings

class LLMService:
    def __init__(self):
        # Initialize Hugging Face Hub
        huggingfacehub_api_token = settings.HF_TOKEN

        # Example using HuggingFaceHub with Mistral model
        llm = HuggingFaceHub(
            repo_id="deepseek-ai/DeepSeek-R1",
            huggingfacehub_api_token=huggingfacehub_api_token,
            task="text-generation",
            model_kwargs={"temperature": 0.3, "max_new_tokens": 200}
        )

        # Example using ChatHuggingFace with the language model instance
        self.chat_llm = ChatHuggingFace(llm=llm)

        # Prompt templates
        self.context_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions based on provided context."),
            ("user", "Context: {context}\nQuestion: {question}"),
        ])

        self.general_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a knowledgeable assistant that answers questions based on general knowledge."),
            ("user", "Question: {question}"),
        ])

        self.parser = StrOutputParser()

        # Initialize chains
        self.context_chain = self.context_prompt | self.chat_llm | self.parser
        self.general_chain = self.general_prompt | self.chat_llm | self.parser

    def generate_response_with_context(self, question: str, context: str) -> str:
        """Generate response using provided context"""
        try:
            response = self.context_chain.invoke({
                "context": context,
                "question": question
            })
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def generate_general_response(self, question: str) -> str:
        """Generate response using general LLM knowledge"""
        try:
            response = self.general_chain.invoke({
                "question": question
            })
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"

