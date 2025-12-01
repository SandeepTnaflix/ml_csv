"""
Transformers model implementation for HuggingFace models.
"""

from typing import Any, Dict, List, Optional, Union
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from .base import ModelInterface, ModelResponse, FunctionCall


class TransformersModel(ModelInterface):
    """
    Transformers model implementation.
    
    Supports HuggingFace models with QLoRA fine-tuning capability.
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        load_in_8bit: bool = False,
        adapter_path: Optional[str] = None
    ):
        """
        Initialize Transformers model.
        
        Args:
            model_path: Path to model or HuggingFace model ID
            device: Device to run on ("cpu", "cuda", etc.)
            load_in_8bit: Whether to use 8-bit quantization
            adapter_path: Path to QLoRA adapter (optional)
        """
        self.model_path = model_path
        self.device = device
        self.load_in_8bit = load_in_8bit
        self.adapter_path = adapter_path
        
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[Any] = None
        self.embedding_model: Optional[Any] = None
        
        self._load_model()
    
    def _load_model(self):
        """Load model and tokenizer."""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        model_kwargs = {}
        if self.load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        else:
            model_kwargs["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map=self.device if self.device != "cpu" else None,
            **model_kwargs
        )
        
        # Load QLoRA adapter if provided
        if self.adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
        
        self.model.eval()
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> ModelResponse:
        """
        Generate text completion.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            ModelResponse with generated content
        """
        # Combine prompts
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        # Tokenize
        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        # Calculate usage
        prompt_tokens = inputs['input_ids'].shape[1]
        completion_tokens = outputs[0].shape[0] - prompt_tokens
        
        return ModelResponse(
            content=generated_text,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        )
    
    async def function_call(
        self,
        prompt: str,
        functions: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> ModelResponse:
        """
        Generate response with function calling support.
        
        Uses structured prompting for function calling.
        
        Args:
            prompt: User prompt
            functions: List of available functions
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            ModelResponse with content and function_calls
        """
        # Build function descriptions
        functions_desc = "\n".join([
            f"- {func['name']}: {func.get('description', '')}"
            for func in functions
        ])
        
        enhanced_prompt = f"""{prompt}

Available functions:
{functions_desc}

Respond in JSON format with your reasoning and any function calls needed.
"""
        
        response = await self.generate(
            prompt=enhanced_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            **kwargs
        )
        
        # Parse function calls (similar to Ollama implementation)
        function_calls = self._parse_function_calls(response.content, functions)
        
        return ModelResponse(
            content=response.content,
            function_calls=function_calls if function_calls else None,
            usage=response.usage
        )
    
    def _parse_function_calls(
        self,
        content: str,
        functions: List[Dict[str, Any]]
    ) -> Optional[List[FunctionCall]]:
        """Parse function calls from response."""
        import json
        try:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                parsed = json.loads(json_str)
                
                if 'function_calls' in parsed:
                    return [
                        FunctionCall(**fc) for fc in parsed['function_calls']
                    ]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        
        return None
    
    async def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings.
        
        Uses the model's embedding layer or a separate embedding model.
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Single embedding vector or list of embedding vectors
        """
        # For now, use a simple approach with the model's hidden states
        # In production, you might want a dedicated embedding model
        is_single = isinstance(text, str)
        texts = [text] if is_single else text
        
        embeddings = []
        for t in texts:
            inputs = self.tokenizer(
                t,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
                # Use mean pooling of last hidden state
                hidden_states = outputs.hidden_states[-1]
                embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy().tolist()
                embeddings.append(embedding)
        
        return embeddings[0] if is_single else embeddings
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            "provider": "transformers",
            "model_path": self.model_path,
            "device": self.device,
            "has_adapter": self.adapter_path is not None
        }
