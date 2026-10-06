from typing import Any, Dict, NamedTuple, Optional
import torch
import torch.nn as nn
from torch import Tensor
from genrec.models.rqvae import RqVae, QuantizeForwardMode
from genrec.modules.t5 import T5ForConditionalGeneration, T5Config
from genrec.modules.ud_schedulers import SDUDModule

class DigerOutput(NamedTuple):
    loss_gen: Tensor
    loss_gen_raw: Tensor
    logits: Tensor
    quantize_loss: Tensor
    recon_loss: Tensor
    sem_ids: Tensor
    embs_norm: Tensor
    p_unique_ids: Tensor
    sigma: Optional[Tensor]

def _offset_encode(codes: Tensor, codebook_size: int, sem_id_dim: int) -> Tensor:
    device = codes.device
    positions = torch.arange(sem_id_dim, device=device) % sem_id_dim
    offsets = positions * codebook_size + 1
    return codes + offsets

class Diger(nn.Module):

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.sem_id_dim = config.get('sem_id_dim', 4)
        self.codebook_size = config.get('codebook_size', 256)
        self.content_dim = config.get('content_dim', 512)
        self.embed_dim = config.get('embed_dim', 32)
        d_model = config.get('d_model', 128)
        self.fixed_gumbel_noise_scale = config.get('fixed_gumbel_noise_scale', 1.0)
        vocab_size = config.get('vocab_size', self.codebook_size * self.sem_id_dim + 1)
        t5config = T5Config(num_layers=config.get('num_layers', 4), num_decoder_layers=config.get('num_decoder_layers', 4), d_model=d_model, d_ff=config.get('d_ff', 1024), num_heads=config.get('num_heads', 6), d_kv=config.get('d_kv', 64), dropout_rate=config.get('dropout_rate', 0.1), vocab_size=vocab_size, pad_token_id=config.get('pad_token_id', 0), eos_token_id=config.get('eos_token_id', 0), decoder_start_token_id=config.get('pad_token_id', 0), feed_forward_proj=config.get('feed_forward_proj', 'relu'))
        self.model = T5ForConditionalGeneration(t5config)
        use_adaptive_selection = config.get('use_adaptive_selection', False)
        hot_threshold_ratio = config.get('hot_threshold_ratio', 1.5)
        usage_momentum = config.get('usage_momentum', 0.99)
        content_hidden_dims = config.get('content_hidden_dims', [256, 128, 64, 32])
        self.rqvae = RqVae(input_dim=self.content_dim, embed_dim=self.embed_dim, hidden_dims=content_hidden_dims, codebook_size=self.codebook_size, codebook_kmeans_init=True, codebook_normalize=False, codebook_sim_vq=False, codebook_mode=QuantizeForwardMode.DIGER, codebook_last_layer_mode=QuantizeForwardMode.DIGER, n_layers=self.sem_id_dim, n_cat_features=0, commitment_weight=config.get('commitment_weight', 0.25), use_adaptive_selection=use_adaptive_selection, hot_threshold_ratio=hot_threshold_ratio, usage_momentum=usage_momentum)
        self.sid_bridge = nn.Linear(self.embed_dim, d_model, bias=False)
        if config.get('use_learnable_sigma', False):
            self.sdud = SDUDModule(initial_std=config.get('initial_std', 2.0), lambda_bias=config.get('sigma_lambda', 1.7))
        else:
            self.sdud = None

    def load_rqvae_pretrained(self, path: str) -> None:
        state = torch.load(path, map_location=next(self.rqvae.parameters()).device, weights_only=False)
        missing, unexpected = self.rqvae.load_state_dict(state['model'], strict=False)
        if unexpected:
            raise RuntimeError(f'Unexpected keys in RQ-VAE checkpoint: {unexpected}')
        if missing and (not all((k.endswith('code_usage_ema') for k in missing))):
            raise RuntimeError(f'Unexpected missing keys in RQ-VAE checkpoint: {missing}')
        for layer in self.rqvae.layers:
            layer.kmeans_initted = True

    def _bridge_embeddings(self, quantized_embeddings: Tensor) -> Tensor:
        embs = quantized_embeddings.permute(0, 2, 1)
        return self.sid_bridge(embs)

    def _gather_history_embeds(self, bridged: Tensor, history_idx: Tensor, history_mask: Tensor):
        B, H = history_idx.shape
        n_layers = bridged.shape[1]
        safe_idx = history_idx.clamp(min=0)
        gathered = bridged[safe_idx]
        inputs_embeds = gathered.reshape(B, H * n_layers, bridged.shape[-1])
        expanded_mask = history_mask.unsqueeze(-1).expand(B, H, n_layers).reshape(B, H * n_layers)
        return (inputs_embeds, expanded_mask)

    def forward(self, unique_content: Tensor, history_idx: Tensor, history_mask: Tensor, target_idx: Tensor, gumbel_t: float=2.0) -> DigerOutput:
        gumbel_noise_scale = self.sdud.get_noise_scale() if self.sdud is not None else self.fixed_gumbel_noise_scale
        quantized = self.rqvae.get_semantic_ids(unique_content, gumbel_t=gumbel_t, gumbel_noise_scale=gumbel_noise_scale)
        rqvae_losses = self.rqvae.compute_losses_from_quantized(quantized, unique_content)
        bridged = self._bridge_embeddings(quantized.embeddings)
        inputs_embeds, expanded_mask = self._gather_history_embeds(bridged, history_idx, history_mask)
        target_sem_ids = quantized.sem_ids[target_idx]
        labels = _offset_encode(target_sem_ids.detach(), self.codebook_size, self.sem_id_dim)
        outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=expanded_mask, labels=labels)
        loss_gen_raw = outputs.loss
        if self.sdud is not None:
            loss_gen = self.sdud.compute_uncertainty_loss(loss_gen_raw)
            sigma = self.sdud.sigma.detach()
        else:
            loss_gen = loss_gen_raw
            sigma = None
        return DigerOutput(loss_gen=loss_gen, loss_gen_raw=loss_gen_raw, logits=outputs.logits, quantize_loss=rqvae_losses.rqvae_loss, recon_loss=rqvae_losses.reconstruction_loss, sem_ids=quantized.sem_ids, embs_norm=rqvae_losses.embs_norm, p_unique_ids=rqvae_losses.p_unique_ids, sigma=sigma)

    @torch.no_grad()
    def generate(self, unique_content: Tensor, history_idx: Tensor, history_mask: Tensor, num_beams: int=30, max_length: Optional[int]=None, logit_processor=None) -> Tensor:
        was_training = self.rqvae.training
        self.rqvae.eval()
        try:
            quantized = self.rqvae.get_semantic_ids(unique_content)
            bridged = self._bridge_embeddings(quantized.embeddings)
            inputs_embeds, expanded_mask = self._gather_history_embeds(bridged, history_idx, history_mask)
            out = self.model.generate(inputs_embeds=inputs_embeds, attention_mask=expanded_mask, max_length=max_length or self.sem_id_dim + 1, num_beams=num_beams, num_return_sequences=num_beams, logit_processor=logit_processor)
        finally:
            self.rqvae.train(was_training)
        return out

    @torch.no_grad()
    def encode_catalog_sids(self, content_features: Tensor, batch_size: int=4096) -> Tensor:
        was_training = self.rqvae.training
        self.rqvae.eval()
        out_chunks = []
        try:
            n = content_features.shape[0]
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                chunk = content_features[start:end]
                quantized = self.rqvae.get_semantic_ids(chunk)
                out_chunks.append(quantized.sem_ids)
        finally:
            self.rqvae.train(was_training)
        return torch.cat(out_chunks, dim=0)
