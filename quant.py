import argparse, os, yaml
from lmms_eval.models import get_model
from qmllm.models import get_process_model
from qmllm.calibration.coco_vl import get_multimodal_calib_dataset
from qmllm.quantization.quant_wrapper import qwrapper
from qmllm.test.accuracy_test import evaluate


def parse_quant_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="", help="Path to a yaml file specifying all eval arguments, will ignore cli arguments if specified")
    parser.add_argument("--model", default="hf", help="Name of model e.g. `hf`")
    parser.add_argument("--process_model", default=None, help="Preprocess model class")
    parser.add_argument("--model_args", default="",
        help="String arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`")
    parser.add_argument("--batch_size", "-b", type=str, default=1, metavar="auto|auto:N|N",
        help="Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.",)
    parser.add_argument("--device", type=str, default='cuda:0', help="Device to use (e.g. cuda, cuda:0, cpu)")

    # calibration parameters
    parser.add_argument("--n_samples", default=128, type=int)
    parser.add_argument("--caption_path", default="", type=str)
    parser.add_argument("--image_folder", default="", type=str)

    # TODO: quantization parameters
    parser.add_argument("--method", default="TLQ")
    parser.add_argument("--grad_threshold", default=0., help='threshold to select important tokens')
    parser.add_argument("--catch_grad_mode", default='base', choices=['base', 'topk'], type=str)
    parser.add_argument("--pass_quantized_act", default=False, type=bool)
    parser.add_argument("--w_bit", default=8, type=int)
    parser.add_argument("--a_bit", default=16, type=int)
    parser.add_argument("--w_group", default=128, type=int)
    parser.add_argument("--run_process", default=False)
    parser.add_argument("--quant_type", default='real', choices=['real', 'pseudo', None])
    parser.add_argument("--loss_mode", type=str, default='mae', choices=['mae', 'mse'])
    parser.add_argument("--save_scale_path", default=None, type=str)

    parser.add_argument("--tasks", default='mmmu_val', choices=['mmmu_val', 'vizwiz_vqa_val', 'text_vqa_val'], 
                        nargs="+", type=lambda s: [x.strip() for x in s.split(",")])
    parser.add_argument("--output_path", default='./log/', type=str)
    parser.add_argument("--seed", default="0,1234,1234,1234", nargs="+", type=lambda s: [x.strip() for x in s.split(",")],
                        help="Accepts a comma-separated list of 4 values for python's random, numpy, torch, and fewshot sampling seed")
    parser.add_argument("--num_fewshot", default=0, type=int)

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_quant_args()
    if args.config:
        assert os.path.exists(args.config), 'Config not exists!'
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        for k, v in config.items():
            setattr(args, k, v)
        if isinstance(args.tasks, str):
            args.tasks = [x.strip() for x in args.tasks.split(",")]
        if isinstance(args.seed, str):
            args.seed = [x.strip() for x in args.seed.split(",") if isinstance(args.seed, str)]
        args.grad_threshold = float(args.grad_threshold)
        args.seed = [eval(x) for x in args.seed]
    print(args)
    
    # load the model
    ModelClass = get_model(args.model)
    lm = ModelClass.create_from_arg_string(
        args.model_args,
        {
            "batch_size": args.batch_size,
            "device_map": "auto"
        },
    )
    Process_ModelClass = get_process_model(args.process_model)
    process_model = Process_ModelClass(lm._model, 
                                       lm._tokenizer, 
                                       lm.processor if hasattr(lm, 'processor') else None)

    # get the input tokens for LLM
    prompt_inputs = None
    prompt_kwargs = None
    if args.run_process:
        prompt_inputs, prompt_kwargs = get_multimodal_calib_dataset(data_path=args.caption_path,
                                                                    image_folder=args.image_folder,
                                                                    model=process_model,
                                                                    n_samples=args.n_samples,
                                                                    few_shot_format=False,
                                                                    interleave_format=False,
                                                                    text_data_path='')
    
    # Quant 
    qwrapper(process_model, prompt_inputs, prompt_kwargs, args)

    # eval
    evaluate(args.model, lm, args.tasks, args)

