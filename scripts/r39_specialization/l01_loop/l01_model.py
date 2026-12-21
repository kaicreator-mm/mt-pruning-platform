"""L01: the Loop on the original Hy-MT3-1.8B. A window of consecutive layers is visited twice: the first visit is the
unchanged layer, the second reads the output of the first through a trainable re-entry and adds what it produced
through an output that starts at zero. The layers are the physical layers of the base; nothing of the base moves.

Arms, as the plan names them before anything runs (W = the layers of the window, h_in = what enters the window):

  off                   h_out = W(h_in)
                        the base as it is
  loop                  h0 = W(h_in);  h_out = h0 + O(W(h0 + R(h0)))
                        one extra visit, reading the output of the first
  equal_compute_nonloop h0 = W(h_in);  h_out = h0 + O(W(h_in + R(h_in)))
                        the same parameters and compute, a second pass reading the input of the window
  direct                v = W(h_in + R(h_in));  h_out = v + O(v)
                        the same parameters, no second pass

R and O are square matrices without bias, float32 over the float16 base. O starts at zero in every arm, so each arm
answers the base token for token before the first update. R starts small and random where its path runs behind O
(loop, equal_compute_nonloop) and at zero where it does not (direct). A second visit writes its keys and values under
the index of its layer plus the number of the layers, in the cache of the request: a logical visit of its own that
reads nothing of the first. The copies of the layers that make the second visit are shallow: they share every weight
with the physical layer and differ in the attention index only. Under gradient checkpointing a copy follows its layer.
"""
import copy
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
if str(NODES) not in sys.path:
    sys.path.insert(0, str(NODES))
import common  # noqa: E402

ARMS = ('off', 'loop', 'equal_compute_nonloop', 'direct')
STRUCTURAL = ('loop', 'equal_compute_nonloop', 'direct')
SECOND_PASS = ('loop', 'equal_compute_nonloop')
REENTRY_SCALE = 0.1                 # the bound of the uniform start of R, relative to the bound of nn.Linear
INIT = {'reentry_behind_output': 'uniform(-1/sqrt(n), 1/sqrt(n)) x %g, seed 0' % REENTRY_SCALE,
        'reentry_direct': 'zeros', 'output': 'zeros'}
_WINDOW = _THROUGH = None


def window_class():
    """LoopWindow and its pass-through place, defined once torch is importable."""
    global _WINDOW, _THROUGH
    if _WINDOW is None:
        from torch import nn

        class LoopWindow(nn.Module):
            """Sits where the first layer of the window sat and holds the layers of the window."""

            def __init__(self, layers, start, offset, mode, hidden):
                super().__init__()
                self.layers = nn.ModuleList(layers)
                self.start, self.offset, self.mode = start, offset, mode
                self.reentry = nn.Linear(hidden, hidden, bias=False)
                self.output = nn.Linear(hidden, hidden, bias=False)
                self.copies = None
                self.watch = None                   # a dict the forward fills with the norms of the stream when set

            def initialize(self, seed):
                """The start of the two matrices, from a generator of their own."""
                import torch
                with torch.no_grad():
                    generator = torch.Generator(device='cpu').manual_seed(seed)
                    bound = 1 / math.sqrt(self.reentry.in_features)
                    for mapping in (self.reentry, self.output):
                        mapping.weight.zero_()
                    if self.mode in SECOND_PASS:
                        noise = torch.rand(self.reentry.weight.shape, generator=generator) * 2 - 1
                        self.reentry.weight.copy_(noise * (bound * REENTRY_SCALE))
                return self

            def visits(self):
                """The copies that make the second visit: the weights of the layer, the attention index of a visit
                of its own; a copy follows the checkpointing of its layer. A copy shares the tensors and the
                submodules of its layer and nothing else (share): its registration and its hooks are its own, so the
                layer keeps its attention, its index and the hooks anyone puts on it."""
                if self.copies is None:
                    copies = []
                    for layer in self.layers:
                        twin = share(layer)
                        attention = share(layer.self_attn)
                        attention.layer_idx = layer.self_attn.layer_idx + self.offset
                        twin.self_attn = attention
                        copies.append(twin)
                    self.copies = copies
                for twin, layer in zip(self.copies, self.layers):
                    twin.gradient_checkpointing = getattr(layer, 'gradient_checkpointing', False)
                    twin._gradient_checkpointing_func = getattr(layer, '_gradient_checkpointing_func', None)
                return self.copies

            def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                        position_embeddings=None, **kwargs):
                call = dict(attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                            use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
                entered = hidden_states
                if self.mode == 'direct':                  # one pass, the same wrappers around it
                    reentered = delta(self.reentry, entered)
                    first = entered + reentered
                    for layer in self.layers:
                        first = layer(first, **call)
                    out = delta(self.output, first)
                    if self.watch is not None:
                        self.watch.update(reentry=relative(reentered, entered), output=relative(out, first))
                    return first + out
                first = entered
                for layer in self.layers:
                    first = layer(first, **call)
                if self.mode == 'off':
                    return first
                if self.watch is not None:
                    self.watch['first_visit_update'] = relative(first - entered, entered)
                source = first if self.mode == 'loop' else entered
                reentered = delta(self.reentry, source)
                state = source + reentered
                last = state
                for twin in self.visits():
                    room(cache, twin.self_attn.layer_idx)
                    last = twin(last, **call)
                out = delta(self.output, last)
                if self.watch is not None:
                    self.watch.update(reentry=relative(reentered, source), second_visit_update=relative(last - state, state),
                                      output=relative(out, first))
                return first + out

        class Through(nn.Module):
            """The place of a layer the block holds: the state passes, with everything the model hands its layers."""

            def forward(self, hidden_states, **kwargs):
                return hidden_states

        _WINDOW, _THROUGH = LoopWindow, Through
    return _WINDOW, _THROUGH


def delta(mapping, states):
    """What a float32 map adds to a stream: computed in float32, back in the dtype of the stream."""
    return mapping(states.float()).to(states.dtype)


def share(module):
    """A copy of a module that shares its tensors and its submodules with it and nothing else: the containers are
    new (a shallow copy would hand the module's own registration and hooks to the copy), the training mode is kept."""
    from torch import nn
    twin = copy.copy(module)
    nn.Module.__init__(twin)
    twin._parameters = type(module._parameters)(module._parameters)
    twin._buffers = type(module._buffers)(module._buffers)
    twin._non_persistent_buffers_set = set(module._non_persistent_buffers_set)
    twin._modules = type(module._modules)(module._modules)
    twin.training = module.training
    return twin


def room(cache, layer_idx):
    """A logical visit needs a slot in the cache of the request. A cache that grows by itself (it replicates its
    layers) makes it on the update; a cache that was built with a fixed list of layers gets it here, of the class
    of its layers. Anything else cannot hold a second visit and stops."""
    if cache is None or getattr(cache, 'layer_class_to_replicate', None) is not None:
        return
    while len(cache.layers) <= layer_idx:
        kind = type(cache.layers[0])
        if kind.__name__ != 'DynamicLayer':
            raise RuntimeError('%s cannot hold a second visit' % kind.__name__)
        cache.layers.append(kind())


def relative(numerator, denominator):
    """The mean over the tokens of |numerator| / |denominator|, token by token."""
    import torch
    num = numerator.detach().float().norm(dim=-1)
    den = denominator.detach().float().norm(dim=-1).clamp_min(1e-12)
    return float((num / den).mean())


def install(model, window, mode, seed=0):
    """Put the block on the model: the first place of the window holds it, the other places of the window pass the
    state through. The block is returned; uninstall(model, block) puts the base back."""
    if mode not in ARMS:
        raise ValueError('unknown arm %r' % mode)
    inner = getattr(model, 'model', model)
    start, size = window
    layers = inner.layers
    if not (isinstance(start, int) and isinstance(size, int) and 0 <= start and start + size <= len(layers)):
        raise ValueError('window %r outside the %d layers' % (window, len(layers)))
    if any(isinstance(layer, window_class()[0]) for layer in layers):
        raise RuntimeError('a block is already installed')
    hidden = layers[start].hidden_size
    block = window_class()[0]([layers[n] for n in range(start, start + size)], start, len(layers), mode, hidden).initialize(seed)
    block.to(device=next(model.parameters()).device)                # the matrices in float32, on the device of the base
    for n in range(start, start + size):
        layers[n] = window_class()[1]()
    layers[start] = block
    return block


def uninstall(model, block):
    """The physical layers back where they were; the block leaves the model with its matrices."""
    inner = getattr(model, 'model', model)
    layers = inner.layers
    if layers[block.start] is not block:
        raise RuntimeError('the block is not where it was installed')
    for n, layer in enumerate(block.layers):
        layers[block.start + n] = layer
    block.layers = type(block.layers)()                             # the layers are the base's again, not the block's
    return model


def trainable(block):
    return [block.reentry.weight, block.output.weight]


def save(block, directory):
    """The state of a block: a config and the two matrices, each file written once; their hashes come back."""
    import torch
    from safetensors.torch import save
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)         # the files below are written once
    tensors = {name: mapping.weight.detach().to('cpu', torch.float32).contiguous()
               for name, mapping in (('reentry', block.reentry), ('output', block.output))}
    with (directory / 'loop_state.safetensors').open('xb') as handle:
        handle.write(save(tensors))
    config = {'format': 'r39-l01-loop', 'window': [block.start, len(block.layers)], 'offset': block.offset,
              'mode': block.mode, 'hidden_size': block.reentry.in_features, 'init': INIT}
    common.write_new(directory / 'loop_config.json', config)
    return {name: common.sha256_file(directory / name) for name in ('loop_config.json', 'loop_state.safetensors')}


def restore(model, directory):
    """The block of a saved state on a base model, with the saved matrices back in place."""
    import torch
    from safetensors.torch import load_file
    directory = Path(directory)
    config = common.read_json(directory / 'loop_config.json')
    if config.get('format') != 'r39-l01-loop':
        raise RuntimeError('not a saved Loop state: %s' % directory)
    tensors = load_file(str(directory / 'loop_state.safetensors'))
    block = install(model, config['window'], config['mode'])
    with torch.no_grad():
        block.reentry.weight.copy_(tensors['reentry'].to(block.reentry.weight.device))
        block.output.weight.copy_(tensors['output'].to(block.output.weight.device))
    return block, config
