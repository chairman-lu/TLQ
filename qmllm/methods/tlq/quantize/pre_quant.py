import torch
import torch.nn as nn
import tqdm
import copy
import gc
import functools
from collections import defaultdict
from typing import List
import sys, pdb, os
from torch.autograd.graph import save_on_cpu

import numpy as np
from torch.nn import CrossEntropyLoss
from transformers.models.bloom.modeling_bloom import BloomForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from qmllm.utils.search import append_str_prefix, get_op_name


from qmllm.methods.tlq.quantize.auto_scale_wa import auto_scale_block_wa
from qmllm.methods.tlq.quantize.auto_scale import auto_scale_block, apply_scale
from qmllm.quantization.qlinear import WALinear
from qmllm.quantization.quant_funcs import pseudo_quantize_tensor
from .quantizer import get_module_by_name_suffix, pseudo_quantize_layer_weight_act
from qmllm.methods.tlq.quantize.utils import batch1_infer

# torch.backends.cudnn.benchmark = False
# torch.use_deterministic_algorithms(True)
# __all__ = ["run_mbq"]

def get_important_tokens(input_grad, current_grad, name, threshold=0.):
    input_grad = input_grad.abs()
    if name in current_grad:
        input_grad = torch.stack([input_grad.squeeze(0), current_grad[name]])    # 2NC
    grad_max = torch.max(input_grad, dim=0)[0]  # NC
    grad = torch.mean(grad_max, dim=1)  # N
    mask = grad > threshold
    idx = mask.nonzero(as_tuple=True)[0]
    if idx.shape[0] == 0:
        # pdb.Pdb(stdin=sys.__stdin__, stdout=sys.__stdout__).set_trace()
        value, idx = torch.max(grad, dim=0)
        print(f'Current module: {name}. No token matches threshold, using max grad token. Value: {value}, idx: {idx}')
    return grad_max, idx

def topk(input_grad, cum_grad, important_tokens, steps, name, threshold):
    B, N, C = input_grad.shape
    assert B == 1

    cum_grad[name] += input_grad.abs()
    if steps[name] == 127:
        grad = cum_grad[name].mean(dim=-1).squeeze(0)   # N
        values, indices = torch.topk(grad, k=int(N * threshold))
        important_tokens[name] = indices
        print(f'selected {len(indices)} tokens in {name}.')

class GradCacheHook:
    def __init__(self, vis_masks, cap_masks, threshold, catch_grad_mode='base'):
        if vis_masks is None or cap_masks is None:
            raise ValueError
        self.hooks = []
        self.vis_masks = vis_masks.cpu()
        self.cap_masks = cap_masks.cpu()
        self.steps = {}
        self.forward_steps = {}
        self.grad_dict = {}
        self.current_grad = {}
        self.important_tokens = {}
        self.outlier_tokens = {}
        self.threshold = threshold
        self.catch_grad_mode = catch_grad_mode
        self.n_samples = 0
        self.p = {}
        self.cum_grad = defaultdict(lambda: 0)
        self.cum_value = defaultdict(lambda: 0)

    @torch.no_grad()
    def cache_forward_hook(self, module, inp, out, name):
        if self.catch_grad_mode == 'optloss2':
            if isinstance(inp, tuple):
                inp = inp[0]
            B, N, C = inp.shape
            assert B == 1
            if name not in self.forward_steps:
                self.forward_steps[name] = 0
            self.cum_value[name] += inp.abs()
            self.forward_steps[name] += 1
            if self.forward_steps[name] == 128:
                x = self.cum_value[name].mean(dim=-1).squeeze(0).float()  # N
                x = x / x.sum()
                x_sorted, idx = torch.sort(x, descending=True)
                cum = torch.cumsum(x_sorted, dim=0)
                k = torch.searchsorted(cum, 0.3).item()
                if k == 1058:
                    pass
                k = min(300, k)
                self.outlier_tokens[name] = idx[:k+1]


    def cache_grad_hook(self, module, inp, out, name):
        # pdb.Pdb(stdin=sys.__stdin__, stdout=sys.__stdout__).set_trace()
        # initialize step counter, we use step counter to find the right mask for the grad
        # print(name, inp[0].shape, out[0].shape)
        if name not in self.steps:
            self.steps[name] = 0

        if name not in self.grad_dict:
            self.grad_dict[name] = {"vis_grad": [], "cap_grad": []}

        output_grad = out[0].float()
        if self.catch_grad_mode == 'base':
            current_grad, important_tokens = get_important_tokens(inp[0].detach().float(), self.current_grad, name, self.threshold)
            self.current_grad[name] = current_grad
            self.important_tokens[name] = important_tokens
        elif self.catch_grad_mode == 'topk':
            topk(inp[0].detach().float(), self.cum_grad, self.important_tokens, self.steps, name, self.threshold)


        step = self.steps[name]
        B, N, C = output_grad.shape
        for batch_idx in range(B):
            vis_mask = self.vis_masks[step]
            cap_mask = self.cap_masks[step]

            vis_grad = output_grad[batch_idx][vis_mask]
            cap_grad = output_grad[batch_idx][cap_mask]
            vis_grad_avg = vis_grad.abs().mean()
            cap_grad_avg = cap_grad.abs().mean()

            self.grad_dict[name]["vis_grad"].append(vis_grad_avg.detach().cpu())
            self.grad_dict[name]["cap_grad"].append(cap_grad_avg.detach().cpu())

            step = step + 1

        self.steps[name] = step


    def register_hooks(self, layers):
        for n, m in layers.named_modules():
            if isinstance(m, nn.Linear) and any([_ in n for _ in ["wo", "w2", "down_proj", "o_proj", "v_proj", "gate_proj", "up_proj", "w1", "w3"]]):   #不储存qk
                # print(f"Registering hook for layer.{n}")
                self.hooks.append(
                    m.register_full_backward_hook(
                        functools.partial(self.cache_grad_hook, name=f"layers.{n}")
                    )
                )
                self.hooks.append(
                    m.register_forward_hook(
                        functools.partial(self.cache_forward_hook, name=f"layers.{n}")
                    )
                )

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def get_grad_dict(self):
        return self.grad_dict
    
    def get_avg_grad_dict(self):
        avg_grad_dict = {}

        for name, grad_values in self.grad_dict.items():
            mean_vis = torch.mean(torch.stack(grad_values["vis_grad"]))
            mean_cap = torch.mean(torch.stack(grad_values["cap_grad"]))

            avg_grad_dict[name] = {
                "vis_avg_grad": mean_vis.item(),
                "cap_avg_grad": mean_cap.item()
            }

        return avg_grad_dict
    

def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def get_blocks(model):
    if model.__class__.__name__ == "LlamaForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "LlavaLlamaForCausalLM":
        # layers = [model.model.layers, model.model.vision_tower.vision_tower.vision_model.encoder.layers]
        layers = model.model.layers
    elif model.__class__.__name__ == "LlavaQwenForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "InternLM2ForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "InternVLChatModel":
        layers = model.language_model.model.layers
    elif model.__class__.__name__ == "Qwen2VLForConditionalGeneration":
        layers = model.model.layers
    elif model.__class__.__name__ == "LlavaLlamaModel":
        layers = model.llm.model.layers
    elif isinstance(model, OPTForCausalLM):
        layers = model.model.decoder.layers
    elif isinstance(model, BloomForCausalLM):
        layers = model.transformer.h
    elif "mpt" in str(model.__class__).lower():
        layers = model.transformer.blocks
    elif "falcon" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "bigcode" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "neox" in str(model.__class__).lower():
        layers = model.gpt_neox.layers
    else:
        raise NotImplementedError(type(model))
    return layers


def move_embed(model, device):
    if isinstance(model, LlamaForCausalLM):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif isinstance(model, OPTForCausalLM):
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(
            device
        )
    elif isinstance(model, BloomForCausalLM):
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
        model.transformer.word_embeddings_layernorm = (
            model.transformer.word_embeddings_layernorm.to(device)
        )
    elif "mpt" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.emb_drop = model.transformer.emb_drop.to(device)
    elif "falcon" in str(model.__class__).lower():
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
    elif "bigcode" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.wpe = model.transformer.wpe.to(device)
        model.transformer.drop = model.transformer.drop.to(device)
    elif "neox" in str(model.__class__).lower():
        model.gpt_neox.embed_in = model.gpt_neox.embed_in.to(device)
        model.gpt_neox.emb_dropout = model.gpt_neox.emb_dropout.to(device)
        model.embed_out = model.embed_out.to(device)
    elif model.__class__.__name__ == "LlavaLlamaForCausalLM":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.vision_tower.vision_tower.vision_model.embeddings.to(device)
    elif model.__class__.__name__ == "LlavaQwenForCausalLM":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        # model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif model.__class__.__name__ == "InternLM2ForCausalLM":
        model.model.tok_embeddings = model.model.tok_embeddings.to(device)
    elif model.__class__.__name__ == "InternVLChatModel":
        model.language_model.model.tok_embeddings = model.language_model.model.tok_embeddings.to(device)  
    elif model.__class__.__name__ == "Qwen2VLForConditionalGeneration":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
    elif model.__class__.__name__ == "LlavaLlamaModel":
        model.llm.model.embed_tokens = model.llm.model.embed_tokens.to(device)
    else:
        raise NotImplementedError(type(model))


def process_input(prompt_inputs, prompt_kwargs):
    inputs = {**prompt_inputs, **prompt_kwargs}
    inputs["use_cache"] = False
    vision_mask = inputs.pop("vision_mask", None)
    caption_mask = inputs.pop("caption_mask", None)
    
    return inputs, vision_mask, caption_mask


def apply_mbq(model, mbq_results):
    apply_scale(model, mbq_results["scale"])

@torch.no_grad()
def run_tlq_per_sample(
    model,
    prompt_inputs,
    prompt_kwargs,
    w_bit,
    a_bit,
    q_config,
    auto_scale=True,
    loss_mode="mae",
    wa_quant=False,
    reweight=False,
    threshold=None, 
    catch_grad_mode='base',
    pass_quantized_act=False,
):
    if "bigcode" in str(model.model.__class__).lower():
        # otherwise attention_mask will always be on cpu.
        model.transformer.bias = model.transformer.bias.to("cuda")

    layers = get_blocks(model.model)

    inps = []
    layer_kwargs = {}

    layers[0] = layers[0].cuda()
    move_embed(model.model, "cuda")

    # get input and kwargs to layer 0
    # with_kwargs is only supported in PyTorch 2.0
    # use this Catcher hack for now
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps.append(inp)
            layer_kwargs.update(kwargs)
            raise ValueError  # early exit to break later inference

    # patch layer 0 to catch input and kwargs
    layers[0] = Catcher(layers[0])

    inputs, vision_mask, caption_mask = process_input(prompt_inputs, prompt_kwargs)

    model.to_cuda()
    try:
        model(**inputs)
    except ValueError: # work with early exit
        pass

    model.to_cpu()
    torch.cuda.empty_cache()
    layers[0] = layers[0].module  # restore
    inps = inps[0]
    ori_inps = inps
    layer_kwargs["use_cache"] = False

    layers[0] = layers[0].cpu()
    move_embed(model.model, "cpu")

    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "scale": [],
    }

    # reweight = False
    if reweight:
        important_tokens = None
        model.to_cuda()
        print("Save gradient...")
        # save gradient
        grad_cache = GradCacheHook(vis_masks=vision_mask, cap_masks=caption_mask, threshold=threshold, catch_grad_mode=catch_grad_mode)        
        grad_cache.register_hooks(layers=layers)
        
        with torch.enable_grad():
            mini_batch = 1
            total_samples = next(iter(prompt_inputs.values())).shape[0]
            accum_steps = int(total_samples/mini_batch)
            
            for i in tqdm.tqdm(range(0, total_samples, mini_batch), desc="Running gradient calculation..."):
                mini_inputs = {}
                for k in inputs:
                    if isinstance(inputs[k], torch.Tensor):
                        mini_inputs[k] = inputs[k][i:i+mini_batch]
                
                outputs = model(**mini_inputs)

                loss = outputs[0]

                loss = loss / accum_steps
                with save_on_cpu():
                    loss.backward()
                torch.cuda.empty_cache()

        model.to_cpu()
        torch.cuda.empty_cache()
        grad_avg_dict = grad_cache.get_avg_grad_dict()
        grad_cache.remove_hooks()
        important_tokens = grad_cache.important_tokens
        p = grad_cache.p
        del grad_cache
        

        attn_list = []
        mlp_list = []

        for key_name in grad_avg_dict:
            if "down_" in key_name or "w2" in key_name:
                mlp_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / grad_avg_dict[key_name]["cap_avg_grad"])
            if "o_proj" in key_name or "wo" in key_name:
                attn_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / grad_avg_dict[key_name]["cap_avg_grad"])

        attn_median = np.median(attn_list)
        mlp_median = np.median(mlp_list)

    gc.collect()
    torch.cuda.empty_cache()

    # solve layer by layer
    for i in tqdm.tqdm(range(len(layers)), desc="Running TLQ..."):
        layer = layers[i]
        # layer = layer.cuda()
        named_linears = get_named_linears(layer)

        # firstly, get input features of all linear layers
        def cache_input_hook(m, x, y, name, feat_dict):
            x = x[0]
            x = x.detach().cpu()
            torch.cuda.empty_cache()
            feat_dict[name].append(x)

        input_feat = defaultdict(list)
        handles = []
        for name in named_linears:
            handles.append(
                named_linears[name].register_forward_hook(
                    functools.partial(cache_input_hook, name=name, feat_dict=input_feat)
                )
            )
        try:
            current_device = model.model.hf_device_map[f'model.layers.{i}']
        except Exception as e:
            current_device = 0
        layer = layer.to(f'cuda:{current_device}')
        inps = inps.to(f'cuda:{current_device}')
        ori_inps = ori_inps.to(f'cuda:{current_device}')
        for k in layer_kwargs:
            if isinstance(layer_kwargs[k], torch.Tensor):
                layer_kwargs[k] = layer_kwargs[k].to(f'cuda:{current_device}')
            if k == 'position_embeddings':
                # for j in range(len(layer_kwargs[k])):
                #     layer_kwargs[k][j] = layer_kwargs[k][j].to(f'cuda:{current_device}')
                layer_kwargs[k] = tuple(
                    t.to(f'cuda:{current_device}') for t in layer_kwargs[k]
                )
                
        # get output as next layer's input
        if pass_quantized_act:
            output = batch1_infer(layer, inps, layer_kwargs)
        else:
            inps = batch1_infer(layer, inps, layer_kwargs)
        for h in handles:
            h.remove()
        # now solve for scaling
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}

        # Clear GPU memory
        torch.cuda.empty_cache()
        # if i < 26:
        #     continue

        if reweight:
            scale_reweight_ratio_dict = {}
            for key, value in grad_avg_dict.items():
                item_list = key.split(".")
                if str(i) in item_list:
                    if "wo" in item_list or "o_proj" in item_list:  # 使vis/cap的比值始终高于中位数,相当于一个托底避免vis比重过低.
                        scale_reweight_ratio_dict["attn"] = max((value["vis_avg_grad"] / value["cap_avg_grad"]), attn_median)
                    elif "w2" in item_list or "down_proj" in item_list:
                        scale_reweight_ratio_dict["mlp"] = max((value["vis_avg_grad"] / value["cap_avg_grad"]), mlp_median)
        else:
            scale_reweight_ratio_dict = {
                "attn": None,
                "mlp": None
            }

        if (
            auto_scale
        ):  # if it applies, we should also modify the input_feat with scales
            if not reweight:
                ans_mask = None
                vis_mask = None
            else:
                ans_mask = caption_mask
                vis_mask = vision_mask
            
            layer_important_tokens = {}
            layer_p = {}
            for k in important_tokens:
                if str(i) in k.split('.'):
                    new_k = k.replace(f'layers.{i}.', '')
                    layer_important_tokens[new_k] = important_tokens[k]
            for k in p:
                if str(i) in k.split('.'):
                    new_k = k.replace(f'layers.{i}.', '')
                    layer_p[new_k] = p[k]
            if wa_quant:
                scales_list = auto_scale_block_wa(
                    layer,
                    layer_kwargs,
                    w_bit=w_bit,
                    a_bit=a_bit,
                    q_config=q_config,
                    input_feat=input_feat,
                    ori_input_feat=None,
                    ans_mask=ans_mask,
                    vis_mask=vis_mask,
                    reweight_ratio_dict=scale_reweight_ratio_dict,
                    loss_mode=loss_mode,
                    device_id=current_device,
                    important_tokens=layer_important_tokens,
                    p=layer_p,
                    layer_id=i,
                    catch_grad_mode=catch_grad_mode,
                    )
            else:
                raise NotImplementedError

            model.to_cuda()
            apply_scale(layer, scales_list)
            if pass_quantized_act:
                pseudo_quantize_layer_weight_act(layer, w_bit, a_bit)
                inps = batch1_infer(layer, inps, layer_kwargs)
            model.to_cpu()

            # append prefix to make names global
            results["scale"] += append_str_prefix(
                scales_list, get_op_name(model.model, layer) + "."
            )

        # Clear GPU memory
        torch.cuda.empty_cache()

        layer = layer.cpu()
        # Haotian: check activation replacement
        del input_feat
        gc.collect()
        torch.cuda.empty_cache()

    return results