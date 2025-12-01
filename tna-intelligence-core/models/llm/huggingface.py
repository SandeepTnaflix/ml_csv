"""
HuggingFace LLM Implementation
==============================

Local LLM inference using HuggingFace Transformers.

Supports:
- Mistral
- Phi
- Qwen
- Any compatible HuggingFace model

Features:
- Quantization (4-bit, 8-bit)
- LoRA/QLoRA adapters
- GPU/CPU inference
- Batched generation

Usage:
    from models.llm import HuggingFaceLLM
    from core.config import get_config
    
    config = get_config()
    llm = HuggingFaceLLM(config.model.llm)
    
    async with llm:
        response = await llm.generate("Explain this pattern...")
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, AsyncIterator

from models.base import (
    BaseLLM, 
    LLMResponse, 
    Message, 
    ModelStatus,
    ToolDefinition,
    ToolCall
)
from core.config import LLMConfig
from core.registry import get_registry

logger = logging.getLogger(__name__)


class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace Transformers-based LLM.
    
    Supports local inference of models like:
    - mistralai/Mistral-7B-Instruct-v0.2
    - microsoft/phi-3-mini-4k-instruct
    - Qwen/Qwen2.5-7B-Instruct
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize the HuggingFace LLM.
        
        Args:
            config: LLM configuration
        """
        super().__init__(config)
        self._device = None
        self._generation_config = None
    
    async def load(self) -> bool:
        """
        Load the model into memory.
        
        Handles quantization and device placement automatically.
        
        Returns:
            True if successfully loaded
        """
        self._set_status(ModelStatus.LOADING)
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            logger.info(f"Loading model: {self.config.model_name}")
            
            # Determine device
            if self.config.device == "auto":
                if torch.cuda.is_available():
                    self._device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self._device = "mps"
                else:
                    self._device = "cpu"
            else:
                self._device = self.config.device
            
            logger.info(f"Using device: {self._device}")
            
            # Load in executor to not block event loop
            loop = asyncio.get_event_loop()
            self._tokenizer, self._model = await loop.run_in_executor(
                None,
                lambda: self._load_model()
            )
            
            self._set_status(ModelStatus.LOADED)
            logger.info(f"Model loaded successfully on {self._device}")
            return True
            
        except ImportError as e:
            error = f"Required packages not installed: {e}"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise ImportError(error)
            
        except Exception as e:
            error = f"Failed to load model: {e}"
            self._set_status(ModelStatus.ERROR)
            logger.error(error)
            raise RuntimeError(error)
    
    def _load_model(self):
        """
        Synchronous model loading (runs in executor).
        
        Returns:
            Tuple of (tokenizer, model)
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        
        # Set padding token if needed
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Configure quantization
        quantization_config = None
        if self.config.quantization == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        elif self.config.quantization == "8bit":
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True
            )
        
        # Load model
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto" if self._device != "cpu" else None,
        }
        
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
        elif self._device == "cpu":
            model_kwargs["torch_dtype"] = torch.float32
        else:
            model_kwargs["torch_dtype"] = torch.float16
        
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **model_kwargs
        )
        
        if self._device == "cpu" and not quantization_config:
            model = model.to("cpu")
        
        model.eval()
        
        return tokenizer, model
    
    async def unload(self) -> None:
        """Unload the model from memory."""
        if self._model is not None:
            import torch
            del self._model
            self._model = None
            
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
            
        # Clear CUDA cache
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        
        self._set_status(ModelStatus.UNLOADED)
        logger.info("Model unloaded")
    
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        if not self.is_loaded:
            await self.load()
        
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature
        
        try:
            import torch
            
            loop = asyncio.get_event_loop()
            
            def run_generation():
                # Tokenize
                inputs = self._tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=4096
                )
                
                # Move to device
                if self._device != "cpu":
                    inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
                
                prompt_length = inputs["input_ids"].shape[1]
                
                # Generate
                with torch.no_grad():
                    outputs = self._model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature if temperature > 0 else 1.0,
                        do_sample=temperature > 0,
                        top_p=self.config.top_p,
                        pad_token_id=self._tokenizer.pad_token_id,
                        eos_token_id=self._tokenizer.eos_token_id,
                        **kwargs
                    )
                
                # Decode only the new tokens
                generated_ids = outputs[0][prompt_length:]
                generated_text = self._tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True
                )
                
                # Apply stop sequences
                if stop:
                    for stop_seq in stop:
                        if stop_seq in generated_text:
                            generated_text = generated_text.split(stop_seq)[0]
                
                return generated_text, prompt_length, len(generated_ids)
            
            text, prompt_tokens, completion_tokens = await loop.run_in_executor(
                None, run_generation
            )
            
            return LLMResponse(
                text=text.strip(),
                finish_reason="stop",
                model=self.config.model_name,
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise RuntimeError(f"Generation failed: {e}")
    
    async def chat(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response from chat messages.
        
        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse with generated text
        """
        if not self.is_loaded:
            await self.load()
        
        # Format messages for the model
        prompt = self._format_chat_messages(messages)
        
        return await self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
    
    def _format_chat_messages(self, messages: List[Message]) -> str:
        """
        Format chat messages for the model.
        
        Uses the tokenizer's chat template if available.
        
        Args:
            messages: List of messages
            
        Returns:
            Formatted prompt string
        """
        # Convert to dict format
        message_dicts = [m.to_dict() for m in messages]
        
        # Try to use the tokenizer's chat template
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(
                    message_dicts,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except:
                pass
        
        # Fallback to simple formatting
        formatted = []
        for msg in messages:
            if msg.role == "system":
                formatted.append(f"<|system|>\n{msg.content}")
            elif msg.role == "user":
                formatted.append(f"<|user|>\n{msg.content}")
            elif msg.role == "assistant":
                formatted.append(f"<|assistant|>\n{msg.content}")
        
        formatted.append("<|assistant|>\n")
        return "\n".join(formatted)
    
    async def stream(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream generated text token by token.
        
        Note: Actual streaming requires TextIteratorStreamer.
        This is a simplified implementation.
        """
        # For true streaming, use TextIteratorStreamer from transformers
        # This is a simplified version
        response = await self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        
        # Simulate streaming by yielding chunks
        words = response.text.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word


# Register with the component registry
def _register():
    """Register the HuggingFace LLM."""
    registry = get_registry()
    registry.register_llm("huggingface", HuggingFaceLLM)
    registry.register_llm("mistral", HuggingFaceLLM)
    registry.register_llm("phi", HuggingFaceLLM)
    registry.register_llm("qwen", HuggingFaceLLM)

_register()
