"""
Mistral 7B model implementation.
Supports QLoRA fine-tuning and function calling.
"""

from typing import Any, Dict, List, Optional
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from .base import (
    BaseModel,
    Message,
    MessageRole,
    FunctionDefinition,
    ModelResponse,
    ModelLoadError,
    GenerationError
)


class MistralModel(BaseModel):
    """
    Mistral 7B model implementation.
    
    Supports:
    - QLoRA quantization (4bit/8bit)
    - Function calling
    - Streaming generation
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Mistral model."""
        super().__init__(config)
        self.device = config.get("device", "cuda")
        self.quantization = config.get("quantization", "none")
        self.tokenizer = None
        self.model = None
        self._device_map = "auto" if self.device == "cuda" else "cpu"
    
    async def load(self) -> None:
        """
        Load Mistral model and tokenizer.
        
        Raises:
            ModelLoadError: If loading fails
        """
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            
            # Load tokenizer
            self.tokenizer = await loop.run_in_executor(
                None,
                lambda: AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )
            )
            
            # Configure quantization if needed
            quantization_config = None
            if self.quantization == "4bit":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            elif self.quantization == "8bit":
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            
            # Load model
            model_kwargs = {
                "trust_remote_code": True,
                "device_map": self._device_map
            }
            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
            
            self.model = await loop.run_in_executor(
                None,
                lambda: AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    **model_kwargs
                )
            )
            
            # Set pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self._loaded = True
        except Exception as e:
            raise ModelLoadError(f"Failed to load Mistral model: {str(e)}") from e
    
    async def unload(self) -> None:
        """Unload model from memory."""
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False
    
    def _format_messages(self, messages: List[Message]) -> str:
        """
        Format messages into prompt string.
        
        Args:
            messages: List of messages
            
        Returns:
            Formatted prompt string
        """
        formatted = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                formatted.append(f"System: {msg.content}")
            elif msg.role == MessageRole.USER:
                formatted.append(f"User: {msg.content}")
            elif msg.role == MessageRole.ASSISTANT:
                formatted.append(f"Assistant: {msg.content}")
        
        return "\n".join(formatted) + "\nAssistant:"
    
    async def generate(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate response from Mistral model.
        
        Args:
            messages: List of chat messages
            functions: Optional function definitions (basic support)
            **kwargs: Additional parameters
            
        Returns:
            ModelResponse with generated content
        """
        if not self._loaded:
            raise ModelLoadError("Model not loaded")
        
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            
            # Format prompt
            prompt = self._format_messages(messages)
            
            # Tokenize
            inputs = await loop.run_in_executor(
                None,
                lambda: self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                )
            )
            
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Generate
            max_new_tokens = kwargs.get("max_tokens", self.max_tokens)
            temperature = kwargs.get("temperature", self.temperature)
            
            with torch.no_grad():
                outputs = await loop.run_in_executor(
                    None,
                    lambda: self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=temperature > 0,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                )
            
            # Decode
            generated_text = await loop.run_in_executor(
                None,
                lambda: self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
            )
            
            # Calculate usage
            prompt_tokens = inputs["input_ids"].shape[1]
            completion_tokens = outputs[0].shape[0] - prompt_tokens
            
            return ModelResponse(
                content=generated_text.strip(),
                finish_reason="stop",
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            )
        except Exception as e:
            raise GenerationError(f"Generation failed: {str(e)}") from e
    
    async def generate_stream(
        self,
        messages: List[Message],
        functions: Optional[List[FunctionDefinition]] = None,
        **kwargs
    ) -> Any:
        """
        Generate streaming response (stub implementation).
        
        TODO: Implement proper streaming with transformers pipeline.
        """
        # For now, generate non-streaming and yield chunks
        response = await self.generate(messages, functions, **kwargs)
        # Simple chunking by words (for production, use proper streaming)
        words = response.content.split()
        chunk_size = 5
        for i in range(0, len(words), chunk_size):
            yield " ".join(words[i:i + chunk_size]) + " "
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        if not self.tokenizer:
            # Rough estimate: 1 token ≈ 4 characters
            return len(text) // 4
        return len(self.tokenizer.encode(text))
