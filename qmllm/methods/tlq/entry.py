import os
import torch

from qmllm.methods.tlq.quantize.pre_quant import apply_mbq, run_tlq_per_sample
from qmllm.methods.tlq.quantize.quantizer import pseudo_quantize_model_weight_act


def tlq_entry(model, prompt_inputs, prompt_kwargs, run_process: bool, quant_type, scale_path: str=None, zero_point: str=True, q_group_size: int=128, w_bit: int=4, a_bit: int=16, wa_quant: bool=False, reweight: bool=False, loss_mode: str="mae", threshold=None, catch_grad_mode='base', pass_quantized_act=False):
    '''
    model: here the model is the LLM, you have to extract the LLM first! 
    prompt_tokens: the prompt tokens
    prompt_mask: the prompt mask, mask the answer language tokens
    '''
    q_config = {
        "zero_point": zero_point,  # by default True
        "q_group_size": q_group_size,  # whether to use group quantization
    }

    assert scale_path is not None

    # reparameterization
    if run_process:
        model.to_cpu()
        torch.cuda.empty_cache()
        tlq_results = run_tlq_per_sample(      
            model,
            prompt_inputs,
            prompt_kwargs,
            w_bit=w_bit,
            a_bit=a_bit,
            q_config=q_config,
            auto_scale=True,
            loss_mode=loss_mode,
            wa_quant=wa_quant,
            reweight=reweight,
            threshold=threshold,
            catch_grad_mode=catch_grad_mode,
            pass_quantized_act=pass_quantized_act,
        )
        
        dirpath = os.path.dirname(scale_path)
        os.makedirs(dirpath, exist_ok=True)
        
        torch.save(tlq_results, scale_path)
        print("TLQ results saved at", scale_path)
        exit()

    if quant_type == 'pseudo':
        tlq_results = torch.load(scale_path, map_location="cpu")
        apply_mbq(model.model, tlq_results)

        # weight activation quantization
        pseudo_quantize_model_weight_act(model.model, w_bit=w_bit, a_bit=a_bit)

    return model
