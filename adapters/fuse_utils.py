import copy
import torch
from transformers import AutoModelForSequenceClassification
from peft import PeftModel

def _state_dict_cpu(m):
    return {k: v.detach().cpu() for k, v in m.state_dict().items()}

def _merged_state_dict(base_model, adapter_path):
    with torch.no_grad():
        m = copy.deepcopy(base_model)
        m = PeftModel.from_pretrained(m, adapter_path)
        m = m.merge_and_unload()
        return _state_dict_cpu(m)

def fuse_adapters(adapter_paths, weights=None, base_model_name="roberta-base", num_labels=2):
    base = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=num_labels)
    base_sd = _state_dict_cpu(base)

    merged_sds = [_merged_state_dict(base, p) for p in adapter_paths]

    if weights is None:
        weights = [1.0 / len(adapter_paths)] * len(adapter_paths)
    else:
        s = sum(weights)
        weights = [w / s for w in weights]

    fused_sd = copy.deepcopy(base_sd)
    with torch.no_grad():
        for name, base_param in base_sd.items():
            delta_sum = None
            for sd, w in zip(merged_sds, weights):
                if name in sd:
                    delta = sd[name] - base_param
                    delta_sum = delta * w if delta_sum is None else delta_sum + delta * w
            if delta_sum is not None:
                fused_sd[name] = base_param + delta_sum

    fused = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=num_labels)
    fused.load_state_dict(fused_sd, strict=False)
    return fused
