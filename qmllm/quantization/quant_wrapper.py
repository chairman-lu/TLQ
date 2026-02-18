import os
from qmllm.methods.tlq.entry import tlq_entry


def qwrapper(model, prompt_inputs, prompt_kwargs, args):
    if args.method == 'tlq':
        wa_quant = args.w_bit < 16 and args.a_bit < 16
        model = tlq_entry(model, prompt_inputs, prompt_kwargs, 
                            run_process=args.run_process, 
                            quant_type=args.quant_type, 
                            scale_path=args.save_scale_path, 
                            q_group_size=args.w_group, 
                            w_bit=args.w_bit, 
                            a_bit=args.a_bit, 
                            wa_quant=wa_quant, 
                            reweight=True,
                            loss_mode=args.loss_mode,
                            threshold=args.grad_threshold,
                            catch_grad_mode=args.catch_grad_mode,
                            pass_quantized_act=args.pass_quantized_act)
    else:
        raise NotImplementedError

    return model