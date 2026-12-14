"""Write a model and its tokenizer as a GGUF file that llama.cpp can run."""

import gguf

from .archs import ARCHS

TOKEN_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\t": "\\t", "\r": "\\r"}


def export(model, tokenizer, path):
    c = model.config
    w = gguf.GGUFWriter(path, c.arch)
    w.add_name("daedalus-slm")
    w.add_context_length(c.context)
    w.add_embedding_length(c.dim)
    w.add_block_count(c.n_layers)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    # llama.cpp has no plain character tokenizer. Its "rwkv" tokenizer matches the longest
    # vocabulary entry against raw bytes and adds no BOS/EOS, so with one-character entries
    # it splits text exactly as CharTokenizer does. Its entries are stored backslash-escaped.
    w.add_tokenizer_model("rwkv")
    w.add_token_list(["".join(TOKEN_ESCAPES.get(ch, ch) for ch in tok) for tok in tokenizer.tokens])

    ARCHS[c.arch].write_gguf(model, w)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
