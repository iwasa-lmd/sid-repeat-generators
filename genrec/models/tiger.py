import torch
import torch.nn as nn
import torch.nn.functional as F
from genrec.modules.t5 import T5ForConditionalGeneration, T5Config
from typing import Dict, Any

class Tiger(nn.Module):

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        t5config = T5Config(num_layers=config.get('num_layers', 4), num_decoder_layers=config.get('num_decoder_layers', 4), d_model=config.get('d_model', 128), d_ff=config.get('d_ff', 1024), num_heads=config.get('num_heads', 6), d_kv=config.get('d_kv', 64), dropout_rate=config.get('dropout_rate', 0.1), vocab_size=config.get('vocab_size', 769), pad_token_id=config.get('pad_token_id', 0), eos_token_id=config.get('eos_token_id', 0), decoder_start_token_id=config.get('pad_token_id', 0), feed_forward_proj=config.get('feed_forward_proj', 'relu'))
        self.model = T5ForConditionalGeneration(t5config)
        self.sem_id_dim = config.get('sem_id_dim', 3)

    @property
    def num_parameters(self):
        total = sum((p.numel() for p in self.parameters() if p.requires_grad))
        emb = sum((p.numel() for p in self.model.get_input_embeddings().parameters() if p.requires_grad))
        return (total, emb)

    def forward(self, input_ids, attention_mask=None, labels=None, temperature: float=1.0):
        if temperature == 1.0:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            return (outputs.loss, outputs.logits)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=None, decoder_input_ids=self.model._shift_right(labels) if labels is not None else None)
        loss = None
        if labels is not None:
            loss = F.cross_entropy((outputs.logits / temperature).view(-1, outputs.logits.size(-1)), labels.view(-1), ignore_index=-100)
        return (loss, outputs.logits)

    def generate(self, input_ids, attention_mask=None, num_beams=20, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=None, logit_processor=None):
        K = num_return_sequences if num_return_sequences is not None else num_beams
        return self.model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=self.sem_id_dim + 1, num_beams=num_beams, num_return_sequences=K, do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p, logit_processor=logit_processor)

    def encode(self, input_ids, attention_mask=None):
        return self.model.encoder(input_ids=input_ids, attention_mask=attention_mask)

    def decode_step(self, encoder_outputs, attention_mask, decoder_input_ids, past_key_values=None):
        out = self.model.forward(encoder_outputs=encoder_outputs, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids if past_key_values is None else decoder_input_ids[:, -1:], use_cache=True, past_key_values=past_key_values)
        return (out.logits[:, -1, :], out.past_key_values)
