import os
import json
import torch
import numpy as np

from PIL import Image
from datasets import load_dataset

def load_image(image_path):
    # Load the image using use PIL, we don't support tcs_loader
    return Image.open(image_path).convert('RGB')


def get_multimodal_calib_dataset(
    data_path,
    image_folder,
    model,
    n_samples=128,
    few_shot_format=False,
    interleave_format=False,
    text_data_path=None,
    shuffle=True, 
):
    if data_path.endswith(".jsonl"):
        dataset = []
        with open(data_path, "r") as json_file:
            for line in json_file:
                dataset.append(json.loads(line.strip()))
    elif data_path.endswith(".json"):
        with open(data_path, "r") as json_file:
            dataset = json.load(json_file)
    else:
        raise ValueError(f"Unsupported file type: {data_path}")
    
    if shuffle:
        rng = np.random.default_rng()
        rng.shuffle(dataset)

    data_list = []
    for i in range(n_samples):
        i = i % len(dataset)
        data_item = dataset[i]
        if 'image' in data_item and len(data_item['image']) != 0:
            if type(data_item['image']) == list:
                images = []
                for image_path in data_item['image']:
                    # Merge the image path
                    full_image_path = os.path.join(image_folder, image_path)
                    image = load_image(full_image_path)
                    images.append(image)
            else:
                images = []
                image_path = data_item['image']
                full_image_path = os.path.join(image_folder, image_path)
                image = load_image(full_image_path)
                images.append(image)
        else:
            images = None
        
        data_dict = model.preprocess_data(images, data_item)
        data_list.append(data_dict)

    if model.__class__.__name__ in ['LLaVA_onevision']:
        examples = model.data_collator(data_list)
        prompt_inputs, prompt_kwargs = llava_ov_encoder_batch1infer(model, examples)
        # prompt_inputs, prompt_kwargs = model.generate_input(examples)
    elif model.__class__.__name__ in ['Qwen2_VL']:
        # prompt_inputs, prompt_kwargs = qwen2vl_encoder_batch1infer(model, data_list)
        examples = model.data_collator(data_list)
        prompt_inputs, prompt_kwargs = model.generate_input(examples)
    else:
        raise NotImplementedError
    return prompt_inputs, prompt_kwargs

        
def llava_ov_encoder_batch1infer(model, examples):
    temp_inputs, temp_kwargs = [], []
    assert len(examples['images']) == len(examples['sample_id']) == len(examples['modalities']) == len(examples['image_sizes']), ''
    assert len(examples['images']) == examples['input_ids'].shape[0] == examples['labels'].shape[0] == examples['attention_mask'].shape[0], ''
    for i in range(len(examples['images'])):
        input = {}
        for k in examples.keys():
            if torch.is_tensor(examples[k]):
                input[k] = examples[k][i].unsqueeze(0)
            elif isinstance(examples[k], list):
                input[k] = [examples[k][i]]
        prompt_input, prompt_kwarg = model.generate_input(input)
        temp_inputs.append(prompt_input)
        temp_kwargs.append(prompt_kwarg)

    max_len = max(x['inputs_embeds'].shape[1] for x in temp_inputs)  # BNC
    for i in range(len(temp_inputs)):
        cur_len = temp_inputs[i]['inputs_embeds'].shape[1]
        temp_inputs[i]['inputs_embeds'] = torch.cat((temp_inputs[i]['inputs_embeds'], torch.zeros((1, max_len - cur_len, temp_inputs[i]['inputs_embeds'].shape[2]), dtype=temp_inputs[i]['inputs_embeds'].dtype, device=temp_inputs[i]['inputs_embeds'].device)), dim=1)
        temp_kwargs[i]['labels'] = torch.cat((temp_kwargs[i]['labels'], torch.full((1, max_len - cur_len), -100, dtype=temp_kwargs[i]['labels'].dtype, device=temp_kwargs[i]['labels'].device)), dim=1)
        temp_kwargs[i]['attention_mask'] = torch.cat((temp_kwargs[i]['attention_mask'], torch.zeros((1, max_len - cur_len), dtype=temp_kwargs[i]['attention_mask'].dtype, device=temp_kwargs[i]['attention_mask'].device)), dim=1)
        temp_kwargs[i]['vision_mask'] = torch.cat((temp_kwargs[i]['vision_mask'], torch.zeros((1, max_len - cur_len), dtype=temp_kwargs[i]['vision_mask'].dtype, device=temp_kwargs[i]['vision_mask'].device)), dim=1)
        temp_kwargs[i]['caption_mask'] = torch.cat((temp_kwargs[i]['caption_mask'], torch.zeros((1, max_len - cur_len), dtype=temp_kwargs[i]['caption_mask'].dtype, device=temp_kwargs[i]['caption_mask'].device)), dim=1)
    new_prompt_inputs, new_prompt_kwargs = {}, {}
    new_prompt_inputs['inputs_embeds'] = torch.cat([x['inputs_embeds'] for x in temp_inputs], dim=0)
    for k in temp_kwargs[0].keys():
        new_prompt_kwargs[k] = torch.cat([x[k] for x in temp_kwargs], dim=0)
    return new_prompt_inputs, new_prompt_kwargs 

def qwen2vl_encoder_batch1infer(model, instances):
    # qwen2_vl's padding side is left
    pad_id = model.tokenizer.pad_token_id
    IGNORE_INDEX = -100
    first = instances[0]
    batch = {}
    inputs = []

    batch_lens = [feat['input_ids'].shape for feat in instances]
    max_item_length = max(batch_lens)[0]
    for idx in range(len(instances)):
        feat = instances[idx]
        temp_input_ids = torch.LongTensor([pad_id] * max_item_length)
        # temp_input_ids[:feat['input_ids'].shape[0]] = feat['input_ids']
        temp_input_ids[-feat['input_ids'].shape[0]:] = feat['input_ids']
        feat['input_ids'] = temp_input_ids
        temp_labels = torch.LongTensor([IGNORE_INDEX] * max_item_length)
        # temp_labels[:feat['labels'].shape[0]] = feat['labels']
        temp_labels[-feat['labels'].shape[0]:] = feat['labels']
        feat['labels'] = temp_labels
        feat['attention_mask'] = feat['input_ids'].ne(pad_id).int()

        for k, v in first.items():
            if k not in ('label', 'pixel_values', 'image_grid_thw') and \
                    v is not None and not isinstance(v, str):
                assert isinstance(v, torch.Tensor)
                batch[k] = instances[idx][k].unsqueeze(0)
            if k in ('pixel_values'):
                assert isinstance(v, torch.Tensor)
                batch[k] = instances[idx][k]
            if k in ('image_grid_thw'):
                assert isinstance(v, torch.Tensor)
                batch[k] = instances[idx][k].unsqueeze(0)
            if k in ('sample_id'):
                batch[k] = instances[idx][k]
        inputs.append(batch)
    prompt_inputs, prompt_kwargs = [], []
    for idx in range(len(inputs)):
        one_prompt_input, one_prompt_kwarg = model.generate_input(inputs[idx])
        prompt_inputs.append(one_prompt_input)
        prompt_kwargs.append(one_prompt_kwarg)
    prompt_input, prompt_kwarg = {}, {}
    prompt_input['inputs_embeds'] = torch.cat([f['inputs_embeds'] for f in prompt_inputs])
    for k, v in prompt_kwargs[0].items():
        prompt_kwarg[k] = torch.cat([f[k] for f in prompt_kwargs])
    return prompt_input, prompt_kwarg



    


    


