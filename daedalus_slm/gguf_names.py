"""Map PyTorch parameter names to llama.cpp's GGUF tensor names."""


def gguf_tensors(model, top, per_layer):
    """Yield (GGUF name, float32 array) for every tensor in the model's state dict.

    top maps whole names ("embed.weight"); per_layer maps the part after "layers.<i>." and is
    written as "blk.<i>.<name>". A name in neither map is a bug, so it raises KeyError.
    """
    for name, tensor in model.state_dict().items():
        if name in top:
            out = top[name]
        else:
            _, i, rest = name.split(".", 2)        # "layers.3.attn.q.weight"
            out = f"blk.{i}.{per_layer[rest]}"
        yield out, tensor.float().cpu().numpy()
