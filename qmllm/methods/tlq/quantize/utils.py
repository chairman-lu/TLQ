import torch

@torch.no_grad()
def get_free_gpu():
    free_mem = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        free_mem.append(free)
    best_gpu = int(torch.argmax(torch.tensor(free_mem)))
    return best_gpu, free_mem

@torch.no_grad()
def batch1_infer(module, x, kwargs):
    # if module.__class__.__name__ == 'Qwen2VLDecoderLayer':
    # print(module.__class__.__name__ )
    if module.__class__.__name__ in ['Qwen2VLDecoderLayer', 'Qwen2VLFlashAttention2']:
        out = []
        for i in range(x.shape[0]):
            mini_input = x[i:i + 1]
            mini_kwarg = {}
            for k in kwargs.keys():
                if k == 'attention_mask':
                    mini_kwarg[k] = kwargs[k][i:i + 1]
                elif k == 'position_ids':
                    mini_kwarg[k] = kwargs[k][:, i:i + 1, :]
                elif k == 'position_embeddings':
                    mini_kwarg[k] = []
                    for j in range(len(kwargs[k])):
                        mini_kwarg[k].append(kwargs[k][j][:, i:i + 1, :, :])
                        # mini_kwarg[k][j] = kwargs[k][j][:, i:i + 1, :, :]
                else:
                    mini_kwarg[k] = kwargs[k]
            one_output = module(mini_input, **mini_kwarg)
            if isinstance(one_output, tuple):
                one_output = one_output[0]
            out.append(one_output)
        out = torch.cat(out)
    else:
        out = []
        for i in range(x.shape[0]):
            mini_input = x[i:i + 1]
            mini_kwarg = {}
            for k in kwargs.keys():
                if k == 'attention_mask':
                    mini_kwarg[k] = kwargs[k][i:i + 1]
                else:
                    mini_kwarg[k] = kwargs[k]
            one_output = module(mini_input, **mini_kwarg)
            if isinstance(one_output, tuple):
                one_output = one_output[0]
            out.append(one_output)
        out = torch.cat(out)
    return out